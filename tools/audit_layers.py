"""Check one local OCI image save and inventory paths in every layer without extracting files."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import posixpath
import re
import shutil
import tarfile
import zlib

CHUNK = 64 * 1024
MAX_JSON = 8 * 1024 * 1024
OCI = "application/vnd.oci.image."
DOCKER = "application/vnd.docker."
SLSA = "https://slsa.dev/provenance/v1"
BUILDKIT = "https://github.com/moby/buildkit/blob/master/docs/attestations/slsa-definitions.md"
INDEX = {OCI + "index.v1+json", DOCKER + "distribution.manifest.list.v2+json"}
MANIFEST = {OCI + "manifest.v1+json", DOCKER + "distribution.manifest.v2+json"}
CONFIG = {OCI + "config.v1+json", DOCKER + "container.image.v1+json"}
LAYERS = {
    OCI + "layer.v1.tar": "tar",
    OCI + "layer.v1.tar+gzip": "gzip",
    DOCKER + "image.rootfs.diff.tar": "tar",
    DOCKER + "image.rootfs.diff.tar.gzip": "gzip",
}


class AuditError(ValueError):
    """Messages contain only static reasons, never untrusted archive contents."""


def require(ok, reason):
    if not ok:
        raise AuditError(reason)


class Header(tarfile.TarInfo):
    @classmethod
    def frombuf(cls, *args):
        # tarfile otherwise treats some corrupt headers after the first file as EOF.
        try:
            item = super().frombuf(*args)
        except tarfile.EOFHeaderError:
            raise
        except tarfile.HeaderError:
            raise AuditError("invalid tar header") from None
        require(item.size >= 0, "negative tar size")
        if item.type in (b"x", b"g", b"X", b"L", b"K"):
            require(item.size <= 1024 * 1024, "oversized extended tar header")
        require(item.type != tarfile.GNUTYPE_SPARSE, "unsupported sparse entry")
        return item


def check_padding(stream):
    while block := stream.read(CHUNK):
        require(not block.strip(b"\0"), "unexpected data after tar end")


class Reader:
    """Hash the exact bytes consumed before or after gzip decoding, including tar padding."""

    def __init__(self, stream):
        self.stream = stream
        self.sha = hashlib.sha256()
        self.size = 0

    def read(self, size):
        block = self.stream.read(size)
        self.sha.update(block)
        self.size += len(block)
        return block

    def digest(self):
        return "sha256:" + self.sha.hexdigest()


def categories(item):
    path = item.name.lower().replace("\\", "/")
    if path.startswith("/") or ".." in path.split("/"):
        yield "unsafe_path"
    name = posixpath.basename(path)
    if name.startswith(".wh."):
        yield "whiteout"
        return
    if item.issym() or item.islnk():
        yield "symlink" if item.issym() else "hardlink"
        target = item.linkname.lower().replace("\\", "/")
        base = posixpath.dirname(path) if item.issym() else ""
        resolved = posixpath.normpath(posixpath.join(base, target))
        if resolved.startswith("/") or resolved == ".." or resolved.startswith("../"):
            yield "absolute_or_escaping_link"
        path += "/" + target
    elif not (item.isreg() or item.isdir()):
        yield "special_file"
    parts = set(path.split("/"))
    if any(part.startswith(".env") for part in parts):
        yield "dotenv"
    if ".git" in parts:
        yield "git"
    if parts & {
        ".ssh",
        ".aws",
        ".kube",
        ".docker",
        ".netrc",
        ".npmrc",
        ".pypirc",
        ".git-credentials",
        "credentials",
        "credentials.json",
        "secrets",
        "token",
        "auth.json",
    }:
        yield "credentials"
    if parts & {"id_rsa", "id_dsa", "id_ed25519", "id_ecdsa"} or any(
        part.endswith((".key", ".pem", ".p12", ".pfx")) for part in parts
    ):
        yield "key_material"
    if any(
        part.endswith((".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".onnx")) for part in parts
    ) or re.search(r"(?:^|/)(?:pytorch_model|consolidated|model)(?:[.-][^/]*)?\.bin(?:/|$)", path):
        yield "model_weights"
    if parts & {"private", "prompts", "datasets", "conversations", "customer_data"} or path.endswith(
        (".jsonl", ".parquet", ".sqlite", ".sqlite3", ".log", ".csv")
    ):
        yield "data_or_logs"


def scan_layer(blob, desc, diff_id, number, origin, samples):
    compression = LAYERS.get(desc["mediaType"])
    require(compression, "unsupported layer format")
    raw = Reader(blob)
    plain = Reader(gzip.GzipFile(fileobj=raw) if compression == "gzip" else raw)
    counts = Counter()
    entries = 0
    with tarfile.open(fileobj=plain, mode="r|", bufsize=CHUNK, tarinfo=Header) as layer:
        for item in layer:
            layer.members.clear()  # Python 3.10–3.12 also cache members in streaming mode.
            entries += 1
            for category in categories(item):
                counts[category] += 1
                bucket = samples[origin][category]
                if len(bucket) < 5:
                    bucket.append({"layer": number, "path": item.name[:512]})
        check_padding(layer.fileobj)
    require(raw.size == desc["size"] and raw.digest() == desc["digest"], "layer blob digest mismatch")
    require(plain.digest() == diff_id, "layer diff_id mismatch")
    return dict(
        origin=origin,
        digest=raw.digest(),
        diff_id=diff_id,
        compression=compression,
        stored_bytes=raw.size,
        tar_bytes=plain.size,
        entries=entries,
        counts=counts,
    )


def check_provenance(attachment, image, metadata):
    """Accept only the BuildKit OCI artifact shape. Digest binding does not authenticate the builder."""
    ref = attachment["annotations"]
    require(
        attachment["mediaType"] == image["mediaType"] == OCI + "manifest.v1+json"
        and attachment["platform"] == {"os": "unknown", "architecture": "unknown"}
        and ref["vnd.docker.reference.digest"] == image["digest"],
        "invalid provenance reference",
    )
    proof = metadata(attachment)
    require(
        proof["schemaVersion"] == 2
        and proof["mediaType"] == attachment["mediaType"]
        and proof["artifactType"] == DOCKER + "attestation.manifest.v1+json"
        and proof["subject"] == {key: image[key] for key in ("mediaType", "digest", "size")},
        "invalid provenance subject",
    )
    config = proof["config"]
    require(
        config["mediaType"] == "application/vnd.oci.empty.v1+json"
        and config["size"] == 2
        and metadata(config) == {},
        "invalid provenance config",
    )
    require(len(proof["layers"]) == 1, "unexpected attestation payload")
    layer = proof["layers"][0]
    require(
        layer["mediaType"] == "application/vnd.in-toto+json"
        and layer["annotations"]["in-toto.io/predicate-type"] == SLSA,
        "unsupported attestation type",
    )
    statement = metadata(layer)
    require(
        statement["_type"] == "https://in-toto.io/Statement/v1"
        and statement["predicateType"] == SLSA
        and statement["subject"]
        and all(s["digest"] == {"sha256": image["digest"][7:]} for s in statement["subject"]),
        "invalid provenance statement binding",
    )
    predicate = statement["predicate"]
    require(
        predicate["buildDefinition"]["buildType"] == BUILDKIT
        and isinstance(predicate["runDetails"]["builder"]["id"], str),
        "invalid BuildKit predicate",
    )
    return dict(
        manifest=attachment["digest"],
        config=config["digest"],
        statement=layer["digest"],
        subject=image["digest"],
        predicate_type=SLSA,
    )


def audit(path, image_id, *, layers=None, base_layers=None, require_provenance=False, oci_dir=None):
    with tarfile.open(path, "r:", tarinfo=Header) as archive:
        files = {}
        for entry in archive:
            require(len(archive.members) <= 4096, "too many archive entries")
            if entry.isdir():
                continue
            name = entry.name.removeprefix("./")
            require(entry.isreg() and name not in files, "duplicate or non-file archive entry")
            files[name] = entry
        check_padding(archive.fileobj)
        used = set()

        def open_file(name, size=None):
            require(name in files, "missing archive entry")
            f = files[name]
            require(size == f.size if size is not None else f.size <= MAX_JSON, "invalid archive entry size")
            used.add(name)
            return archive.extractfile(f)

        def blob_path(desc):
            digest = desc["digest"]
            require(re.fullmatch(r"sha256:[0-9a-f]{64}", digest), "invalid OCI digest")
            return "blobs/sha256/" + digest[7:]

        def metadata(desc):
            with open_file(blob_path(desc)) as stream:
                data = stream.read(MAX_JSON)
            require(len(data) == desc["size"], "metadata size mismatch")
            require(
                "sha256:" + hashlib.sha256(data).hexdigest() == desc["digest"], "metadata digest mismatch"
            )
            return json.loads(data)

        require(json.load(open_file("oci-layout"))["imageLayoutVersion"] == "1.0.0", "unsupported OCI layout")
        node = json.load(open_file("index.json"))
        ids = []
        provenance = None
        for _ in range(8):
            entries = node["manifests"]
            require(node["schemaVersion"] == 2 and len(entries) in (1, 2), "expected a single OCI image")
            attached = [
                d
                for d in entries
                if d.get("annotations", {}).get("vnd.docker.reference.type") == "attestation-manifest"
            ]
            require(len(attached) == len(entries) - 1, "unsupported additional OCI descriptor")
            desc = next(d for d in entries if d not in attached)
            if attached:
                provenance = check_provenance(attached[0], desc, metadata)
            ids.append(desc["digest"])
            node = metadata(desc)
            require(node.get("mediaType", desc["mediaType"]) == desc["mediaType"], "metadata type mismatch")
            if desc["mediaType"] in MANIFEST:
                break
            require(desc["mediaType"] in INDEX, "unsupported manifest type")
        else:
            raise AuditError("excessive OCI nesting")
        require(node["schemaVersion"] == 2 and node["config"]["mediaType"] in CONFIG, "unsupported config")
        require("subject" not in node and "artifactType" not in node, "expected an executable image")
        require(provenance or not require_provenance, "missing BuildKit SLSA provenance")
        config = metadata(node["config"])
        config_id = node["config"]["digest"]
        require(
            desc.get("annotations", {}).get("config.digest", config_id) == config_id,
            "config annotation mismatch",
        )
        if "platform" in desc:
            require(
                all(desc["platform"][k] == config[k] for k in ("architecture", "os")),
                "config platform mismatch",
            )
        require(image_id in [*ids, config_id], "image ID mismatch")
        rootfs = config["rootfs"]
        diffs = rootfs["diff_ids"]
        require(
            rootfs["type"] == "layers"
            and isinstance(diffs, list)
            and len(diffs) == len(node["layers"]) <= 1024,
            "invalid rootfs layers",
        )
        require(layers is None or layers == diffs, "release layer list mismatch")
        if base_layers is not None:
            require(
                isinstance(base_layers, list) and diffs[: len(base_layers)] == base_layers,
                "base layer prefix mismatch",
            )
        if "manifest.json" in files:
            legacy = json.load(open_file("manifest.json"))
            require(
                len(legacy) == 1
                and legacy[0]["Config"] == blob_path(node["config"])
                and legacy[0]["Layers"] == [blob_path(d) for d in node["layers"]],
                "Docker and OCI manifests disagree",
            )

        samples = defaultdict(lambda: defaultdict(list))
        results = []
        totals = Counter()
        for i, (desc, diff) in enumerate(zip(node["layers"], diffs)):
            origin = "unknown" if base_layers is None else "inherited" if i < len(base_layers) else "added"
            with open_file(blob_path(desc), desc["size"]) as stream:
                result = scan_layer(stream, desc, diff, i, origin, samples)
            results.append(result)
            totals.update(result["counts"])
        require(not files.keys() - used, "unreferenced archive payload")
        if oci_dir:
            stage_oci(archive, files, oci_dir)
        return dict(
            integrity="verified",
            image_id=image_id,
            manifest=ids[-1],
            config=config_id,
            provenance=provenance,
            inherited_layers=None if base_layers is None else len(base_layers),
            layers=results,
            counts=totals,
            samples=samples,
            limits="Path review only, up to 5 samples per origin/category. No content, final visibility, COPY attribution or signature verification.",
        )


def stage_oci(archive, files, directory):
    """Stage verified members through the same open archive, even if its path gets replaced."""
    directory.mkdir(mode=0o700)
    try:
        write_layout(archive, files, directory)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise


def write_layout(archive, files, directory):
    (directory / "blobs/sha256").mkdir(parents=True)
    for name, entry in files.items():
        if name == "manifest.json":
            continue
        blob = re.fullmatch(r"blobs/sha256/([a-f0-9]{64})", name)
        require(entry.isreg() and (blob or name in {"oci-layout", "index.json"}), "unexpected OCI path")
        h = hashlib.sha256()
        with archive.extractfile(entry) as source, (directory / name).open("xb") as dest:
            while block := source.read(1024 * 1024):
                h.update(block)
                dest.write(block)
        require(not blob or h.hexdigest() == blob.group(1), "staged blob digest mismatch")


def record(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_JSON + 1)
    require(len(data) <= MAX_JSON, "input record too large")
    return json.loads(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--oci-dir", type=Path, help="stage verified OCI blobs in a new directory for SBOM tools"
    )
    image = parser.add_mutually_exclusive_group(required=True)
    image.add_argument("--image-id")
    image.add_argument("--image-json", type=Path, help="release image.json with image_id and layers")
    parser.add_argument(
        "--require-provenance", action="store_true", help="require a bound BuildKit SLSA v1 statement"
    )
    base = parser.add_mutually_exclusive_group()
    base.add_argument("--scratch", action="store_true", help="final Dockerfile stage starts FROM scratch")
    base.add_argument("--base-layers", type=Path, help="JSON array of base RootFS.Layers")
    args = parser.parse_args()
    try:
        base_layers = [] if args.scratch else None
        if args.base_layers:
            base_layers = record(args.base_layers)
            require(isinstance(base_layers, list), "expected base layer array")
        if args.image_json:
            expected = record(args.image_json)
            args.image_id, layers = expected["image_id"], expected["layers"]
            require(isinstance(layers, list), "expected release layer array")
        else:
            layers = None
        report = audit(
            args.archive,
            args.image_id,
            layers=layers,
            base_layers=base_layers,
            require_provenance=args.require_provenance,
            oci_dir=args.oci_dir,
        )
    except (
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        EOFError,
        KeyError,
        IndexError,
        RecursionError,
        OverflowError,
        tarfile.TarError,
        zlib.error,
    ) as exc:
        reason = str(exc) if isinstance(exc, AuditError) else "invalid input or unreadable archive"
        print(json.dumps({"integrity": "failed", "reason": reason}))
        return 1
    print(json.dumps(report, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
