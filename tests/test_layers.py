"""Small OCI exports exercising both Docker image stores and hidden layer paths."""

import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from tools.audit_layers import AuditError, BUILDKIT, OCI, SLSA, audit


def tar(entries):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as archive:
        for name, data in entries:
            entry = tarfile.TarInfo(name)
            if isinstance(data, str):
                entry.type, entry.linkname = tarfile.SYMTYPE, data
                data = b""
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    return out.getvalue()


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


class SavedImage(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "image.tar"

    def export(
        self, *, nested=False, bad_diff=False, extra=False, corrupt=None, bad_legacy=False, proof=None
    ):
        files = {}

        def put(kind, data):
            if isinstance(data, dict):
                data = json.dumps(data).encode()
            media_type = kind if kind.startswith("application/") else OCI + kind
            result = dict(mediaType=media_type, digest=digest(data), size=len(data))
            files[location(result)] = data
            return result

        def location(desc):
            return "blobs/sha256/" + desc["digest"][7:]

        first = tar([("app/.env.local", b"hidden-value"), ("path/link", "/root/.ssh/hidden-target")])
        second = tar(
            [("app/.wh..env.local", b""), ("x/model.safetensors", b"metadata"), ("dir/big", b"x" * 2100000)]
            + [(f"folder/.git/{i}", b"") for i in range(12)]
        )
        self.layers = [digest(first), digest(second)]
        if bad_diff:
            self.layers.reverse()
        config = put("config.v1+json", {"rootfs": {"type": "layers", "diff_ids": self.layers}})
        layers = [put("layer.v1.tar", first), put("layer.v1.tar+gzip", gzip.compress(second))]
        manifest = put("manifest.v1+json", {"schemaVersion": 2, "config": config, "layers": layers})
        self.manifest, self.config = manifest["digest"], config["digest"]
        index = {"schemaVersion": 2, "manifests": [manifest]}
        if proof:
            subject = self.config if proof == "bad_statement" else self.manifest
            statement = put(
                "application/vnd.in-toto+json",
                {
                    "_type": "https://in-toto.io/Statement/v1",
                    "predicateType": SLSA,
                    "subject": [{"digest": {"sha256": subject[7:]}}],
                    "predicate": {
                        "buildDefinition": {"buildType": BUILDKIT},
                        "runDetails": {"builder": {"id": ""}},
                    },
                },
            )
            statement["annotations"] = {"in-toto.io/predicate-type": SLSA}
            if proof == "corrupt":
                files[location(statement)] = b" " * statement["size"]
            evidence = put(
                "manifest.v1+json",
                {
                    "schemaVersion": 2,
                    "mediaType": OCI + "manifest.v1+json",
                    "artifactType": "application/vnd.docker.attestation.manifest.v1+json",
                    "subject": config if proof == "bad_subject" else manifest,
                    "config": config
                    if proof == "bad_config"
                    else put("application/vnd.oci.empty.v1+json", {}),
                    "layers": [statement] * (2 if proof == "extra" else 1),
                },
            )
            evidence["platform"] = {"architecture": "unknown", "os": "unknown"}
            evidence["annotations"] = {
                "vnd.docker.reference.type": "attestation-manifest",
                "vnd.docker.reference.digest": self.config if proof == "bad_reference" else self.manifest,
            }
            index["manifests"].insert(0, manifest if proof == "unrelated" else evidence)
        if nested or proof:
            index = {"schemaVersion": 2, "manifests": [put("index.v1+json", index)]}
        self.image_id = index["manifests"][0]["digest"]
        files["oci-layout"] = b'{"imageLayoutVersion":"1.0.0"}'
        files["index.json"] = json.dumps(index).encode()
        files["manifest.json"] = json.dumps(
            [{"Config": location(config), "Layers": [] if bad_legacy else [location(d) for d in layers]}]
        ).encode()
        if corrupt:
            selected = {"manifest": manifest, "config": config, "layer": layers[1]}[corrupt]
            key = location(selected)
            data = bytearray(files[key])
            data[4] ^= 1  # Gzip mtime can change without altering the tar or diff_id.
            files[key] = bytes(data)
        if extra:
            put("layer.v1.tar", tar([(".env", b"unreferenced")]))
        self.path.write_bytes(tar(files.items()))

    def test_staging_keeps_blobs_and_rejects_unsafe_paths(self):
        self.export(nested=True)
        out = self.path.parent / "oci"
        audit(self.path, self.image_id, oci_dir=out)
        self.assertTrue((out / "index.json").is_file())
        self.assertFalse((out / "manifest.json").exists())
        for blob in (out / "blobs/sha256").iterdir():
            self.assertEqual(digest(blob.read_bytes()), "sha256:" + blob.name)
        with self.assertRaises(FileExistsError):
            audit(self.path, self.image_id, oci_dir=out)
        invalid = self.path.parent / "invalid"
        self.export(corrupt="layer")
        with self.assertRaisesRegex(AuditError, "layer blob digest"):
            audit(self.path, self.image_id, oci_dir=invalid)
        self.assertFalse(invalid.exists())
        self.path.write_bytes(tar([("../outside", b"unexpected")]))
        with self.assertRaises(AuditError):
            audit(self.path, self.image_id, oci_dir=invalid)
        self.assertFalse((self.path.parent / "outside").exists())

    def test_staging_failure_preserves_existing_owners(self):
        self.export()
        out = self.path.parent / "oci"
        with patch("tools.audit_layers.write_layout", side_effect=OSError("full")):
            with self.assertRaisesRegex(OSError, "full"):
                audit(self.path, self.image_id, oci_dir=out)
        self.assertFalse(out.exists())
        out.mkdir()
        (out / "keep").write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            audit(self.path, self.image_id, oci_dir=out)
        self.assertEqual((out / "keep").read_bytes(), b"existing")

    def test_history_and_bounded_samples(self):
        self.export(nested=True)
        result = audit(self.path, self.manifest, layers=self.layers, base_layers=self.layers[:1])
        self.assertEqual([r["origin"] for r in result["layers"]], ["inherited", "added"])
        self.assertEqual(
            result["counts"],
            {
                "dotenv": 1,
                "whiteout": 1,
                "symlink": 1,
                "absolute_or_escaping_link": 1,
                "credentials": 1,
                "model_weights": 1,
                "git": 12,
            },
        )
        self.assertEqual(len(result["samples"]["added"]["git"]), 5)
        self.assertEqual(result["samples"]["inherited"]["dotenv"][0]["path"], "app/.env.local")
        self.assertNotIn("hidden-", json.dumps(result))

    def test_scratch_and_unknown(self):
        self.export()
        self.assertEqual(audit(self.path, self.config)["layers"][0]["origin"], "unknown")
        self.assertEqual(audit(self.path, self.config, base_layers=[])["inherited_layers"], 0)

    def test_reject_mismatches(self):
        self.export()
        for reason, image, kwargs in [
            ("image ID", digest(b"wrong"), {}),
            ("release layer", self.config, {"layers": []}),
            ("base layer", self.config, {"base_layers": self.layers[1:]}),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(AuditError, reason):
                audit(self.path, image, **kwargs)
        for reason, options in [
            ("metadata digest", {"corrupt": "manifest"}),
            ("metadata digest", {"corrupt": "config"}),
            ("layer blob digest", {"corrupt": "layer"}),
            ("layer diff_id", {"bad_diff": True}),
            ("unreferenced", {"extra": True}),
            ("manifests disagree", {"bad_legacy": True}),
        ]:
            with self.subTest(reason=reason, options=options), self.assertRaisesRegex(AuditError, reason):
                self.export(**options)
                audit(self.path, self.config)

    def test_provenance(self):
        self.export(proof="valid")
        report = audit(self.path, self.image_id, require_provenance=True)
        self.assertEqual(report["provenance"]["subject"], self.manifest)
        self.assertEqual(report["config"], self.config)
        self.assertEqual(len(report["layers"]), 2)
        self.export()
        with self.assertRaisesRegex(AuditError, "missing BuildKit"):
            audit(self.path, self.image_id, require_provenance=True)

    def test_malformed_attachments_fail_even_in_optional_mode(self):
        for case, message in {
            "bad_subject": "provenance subject",
            "bad_reference": "provenance reference",
            "bad_config": "provenance config",
            "corrupt": "metadata digest",
            "bad_statement": "statement binding",
            "unrelated": "additional OCI descriptor",
            "extra": "attestation payload",
        }.items():
            with self.subTest(case=case), self.assertRaisesRegex(AuditError, message):
                self.export(proof=case)
                audit(self.path, self.image_id)

    def test_cli(self):
        self.export()
        record = self.path.with_suffix(".json")
        record.write_text(json.dumps({"image_id": self.manifest, "layers": self.layers}))
        script = Path(__file__).resolve().parents[1] / "tools/audit_layers.py"
        cmd = [sys.executable, "-B", script, self.path, "--image-json", record, "--scratch"]
        result = subprocess.run(cmd, capture_output=True, check=True)
        self.assertEqual(json.loads(result.stdout)["integrity"], "verified")
        self.path.write_bytes(b"hidden-value")
        result = subprocess.run(cmd, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout)["integrity"], "failed")
        self.assertNotIn(b"hidden-value", result.stdout + result.stderr)
