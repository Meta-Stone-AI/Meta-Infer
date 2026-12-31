"""Print a path-free inventory summary from image.json and a completed audit_distribution.sh run.

Keep the original reports for dependency and license review. This tool checks consistency
of local records. It does not authenticate the builder or inspect the image archive.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

AUDIT_FILES = {
    "image.sha256",
    "layers.json",
    "release-check.log",
    "sbom.spdx.json",
    "sbom.syft.json",
    "syft-version.txt",
}
DIGEST = r"sha256:[0-9a-f]{64}"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    require(not path.is_symlink() and path.is_file(), "Expected a regular file")
    return path.read_bytes()


def unique_keys(items):
    obj = dict(items)
    require(len(items) == len(obj), "Duplicate JSON key")
    return obj


def audit_inputs(folder):
    """Read only known filenames, never a path supplied by a checksum record."""
    checks = {}
    for row in read(folder / "SHA256SUMS").decode("ascii").splitlines():
        digest, _, name = row.partition("  ")
        require(name in AUDIT_FILES and name not in checks, "Unexpected or duplicate audit file")
        checks[name] = digest
    require(checks.keys() == AUDIT_FILES, "Incomplete audit")

    def checked(name):
        data = read(folder / name)
        require(hashlib.sha256(data).hexdigest() == checks[name], "Audit checksum mismatch")
        return data

    for name in ("release-check.log", "syft-version.txt"):
        checked(name)
    return checked


def inventory(packages):
    require(
        isinstance(packages, list)
        and packages
        and all(isinstance(p["name"], str) and p["name"].strip() for p in packages),
        "Missing or malformed inventory",
    )
    return packages


def syft_count(data, image, layers):
    source = data["source"]["metadata"]
    labels = source["labels"]
    require(
        source["imageID"] == layers["config"]
        and source["manifestDigest"] == layers["manifest"]
        and labels["org.opencontainers.image.revision"] == image["revision"]
        and labels["org.opencontainers.image.version"] == image["version"]
        and source["os"] == "linux"
        and source["architecture"] == "amd64",
        "Syft image mismatch",
    )
    artifacts = inventory(data["artifacts"])
    return len(artifacts)


def spdx_count(data, manifest):
    packages = inventory(data["packages"])
    require(len(packages) > 1, "Empty SPDX inventory")
    roots = [p for p in packages if p.get("primaryPackagePurpose") == "CONTAINER"]
    require(len(roots) == 1 and roots[0]["versionInfo"] == manifest, "SPDX image mismatch")
    return len(packages) - 1


def summarize(image_file, audit_dir):
    image = json.loads(read(image_file), object_pairs_hook=unique_keys)
    checked = audit_inputs(audit_dir)
    layers = json.loads(checked("layers.json"), object_pairs_hook=unique_keys)
    require(re.fullmatch(r"[0-9a-f]{40}", image["revision"]), "Invalid release revision")
    require(
        re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-(?:alpha|beta|rc)\.[0-9]+)?", image["version"]),
        "Invalid release version",
    )
    require(image["platform"] == "linux/amd64", "Unexpected platform")
    for key in ("image_id", "config", "manifest"):
        require(re.fullmatch(DIGEST, layers[key]), "Invalid digest")
    require(
        layers["integrity"] == "verified"
        and layers["image_id"] == image["image_id"]
        and layers["provenance"]["subject"] == layers["manifest"]
        and not any(layers["counts"].get(key) for key in ("git", "dotenv", "unsafe_path")),
        "Unverified or inconsistent audit",
    )
    ids = image["layers"]
    require(
        ids
        and ids == [row["diff_id"] for row in layers["layers"]]
        and all(re.fullmatch(DIGEST, d) for d in ids),
        "Layer inventory mismatch",
    )
    archive = re.fullmatch(rb"([0-9a-f]{64})  [^\r\n]+\n?", checked("image.sha256"))
    require(archive, "Invalid archive checksum")

    # Each catalog can contain hundreds of MB. Keep only the counts between reads.
    syft = syft_count(json.loads(checked("sbom.syft.json"), object_pairs_hook=unique_keys), image, layers)
    spdx = spdx_count(
        json.loads(checked("sbom.spdx.json"), object_pairs_hook=unique_keys), layers["manifest"]
    )

    require(syft == spdx, "Package counts differ")

    # Only literals, validated identifiers and calculated counts cross the output boundary.
    return {
        "schema": 1,
        "revision": image["revision"],
        "version": image["version"],
        "platform": "linux/amd64",
        "image_id": layers["image_id"],
        "manifest": layers["manifest"],
        "config": layers["config"],
        "archive_sha256": archive[1].decode("ascii"),
        "layer_count": len(ids),
        "syft_packages": syft,
        "spdx_packages": spdx,
        "scope": "Inventory counts only. This summary provides neither an SBOM nor license approval.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_json", type=Path)
    parser.add_argument("audit_directory", type=Path)
    args = parser.parse_args()
    try:
        result = summarize(args.image_json, args.audit_directory)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        # Avoid echoing private paths, untrusted values or raw metadata even on failure.
        sys.exit("Invalid release records. Check image identity, audit checksums and both inventories.")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
