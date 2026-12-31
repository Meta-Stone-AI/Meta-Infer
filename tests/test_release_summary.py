"""Offline fixtures exercise output boundaries and cross-document identity checks."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from release import summary


PRIVATE = "/private/build-session/artifact"
IMAGE = Path("package/image.json")
REVIEW = Path("review")
REV = "a" * 40
VERSION = "1.1.0-rc.1"


def digest(char):
    return "sha256:" + char * 64


class ReleaseSummary(unittest.TestCase):
    def setUp(self):
        self.image = {
            "revision": REV,
            "version": VERSION,
            "platform": "linux/amd64",
            "image_id": digest("1"),
            "layers": [digest("2")],
            "tag": PRIVATE,
            "checks": [PRIVATE],
        }
        self.layers = {
            "integrity": "verified",
            "image_id": digest("1"),
            "config": digest("3"),
            "manifest": digest("4"),
            "provenance": {"subject": digest("4"), "builder": PRIVATE},
            "counts": {PRIVATE: 1},
            "layers": [{"diff_id": digest("2"), "path": PRIVATE}],
            "samples": [PRIVATE],
        }
        self.metadata = {
            "imageID": digest("3"),
            "manifestDigest": digest("4"),
            "os": "linux",
            "architecture": "amd64",
            "labels": {
                "org.opencontainers.image.revision": REV,
                "org.opencontainers.image.version": VERSION,
            },
            "userInput": PRIVATE,
        }
        self.syft = {
            "source": {"name": PRIVATE, "metadata": self.metadata},
            "artifacts": [{"name": PRIVATE, "locations": [PRIVATE]}],
        }
        self.root = {"primaryPackagePurpose": "CONTAINER", "name": PRIVATE, "versionInfo": digest("4")}
        self.spdx = {
            "documentNamespace": PRIVATE,
            "packages": [self.root, {"name": PRIVATE}],
        }
        self.files = {}
        reader = patch.object(summary, "read", self.files.__getitem__)
        reader.start()
        self.addCleanup(reader.stop)

    def prepare(self, archive=None):
        records = {
            "layers.json": json.dumps(self.layers).encode(),
            "sbom.syft.json": json.dumps(self.syft).encode(),
            "sbom.spdx.json": json.dumps(self.spdx).encode(),
            "syft-version.txt": PRIVATE.encode(),
            "release-check.log": PRIVATE.encode(),
            "image.sha256": archive or f"{'5' * 64}  {PRIVATE}\n".encode(),
        }
        self.files[IMAGE] = json.dumps(self.image).encode()
        self.files.update({REVIEW / k: value for k, value in records.items()})
        self.files[REVIEW / "SHA256SUMS"] = "".join(
            f"{hashlib.sha256(value).hexdigest()}  {k}\n" for k, value in records.items()
        ).encode()

    def test_public_schema_excludes_all_free_text_and_spdx_root(self):
        self.prepare()
        result = summary.summarize(IMAGE, REVIEW)
        self.assertEqual(
            result,
            {
                "schema": 1,
                "revision": REV,
                "version": VERSION,
                "platform": "linux/amd64",
                "image_id": digest("1"),
                "config": digest("3"),
                "manifest": digest("4"),
                "layer_count": 1,
                "archive_sha256": "5" * 64,
                "syft_packages": 1,
                "spdx_packages": 1,
                "scope": "Inventory counts only. This summary provides neither an SBOM nor license approval.",
            },
        )
        self.assertNotIn(PRIVATE, json.dumps(result))

    def test_changed_identity_rejected_even_with_regenerated_checksums(self):
        for record, key, value in (
            (self.image, "image_id", digest("a")),
            (self.image, "layers", [digest("9")]),
            (self.image, "platform", PRIVATE),
            (self.metadata, "architecture", "arm64"),
            (self.metadata, "imageID", digest("1")),
            (self.metadata, "manifestDigest", digest("3")),
            (self.metadata["labels"], "org.opencontainers.image.revision", "b" * 40),
            (self.layers["provenance"], "subject", digest("8")),
            (self.layers, "integrity", "unknown"),
            (self.layers, "counts", {"unsafe_path": 1}),
            (self.root, "versionInfo", digest("8")),
            (self.spdx, "packages", [self.root]),
            (self.spdx, "packages", [self.root, self.root]),
            (self.syft, "artifacts", []),
        ):
            with self.subTest(field=key), patch.dict(record, {key: value}):
                self.prepare()
                with self.assertRaises(ValueError):
                    summary.summarize(IMAGE, REVIEW)

    def test_untrusted_fields_cannot_enter_the_output(self):
        for key, bad in (("revision", "c" * 40 + PRIVATE), ("version", "1.0.0-private.build")):
            with (
                self.subTest(field=key),
                patch.dict(self.image, {key: bad}),
                patch.dict(self.metadata["labels"], {"org.opencontainers.image." + key: bad}),
            ):
                self.prepare()
                with self.assertRaises(ValueError):
                    summary.summarize(IMAGE, REVIEW)
        self.prepare(archive=("0" * 64 + "  a\n" + "1" * 64 + "  b\n").encode())
        with self.assertRaises(ValueError):
            summary.summarize(IMAGE, REVIEW)
        with patch.dict(self.metadata, {"imageID": PRIVATE}), patch.dict(self.layers, {"config": PRIVATE}):
            self.prepare()
            with self.assertRaises(ValueError):
                summary.summarize(IMAGE, REVIEW)

    def test_checksum_tampering_and_path_traversal(self):
        for name in summary.AUDIT_FILES:
            with self.subTest(name=name):
                self.prepare()
                self.files[REVIEW / name] += b" "
                with self.assertRaisesRegex(ValueError, "checksum"):
                    summary.summarize(IMAGE, REVIEW)
        self.prepare()
        key = REVIEW / "SHA256SUMS"
        valid = self.files[key]
        for invalid in (valid + valid, b"", valid.replace(b"layers.json", b"../layers.json")):
            self.files[key] = invalid
            with self.assertRaises(ValueError):
                summary.summarize(IMAGE, REVIEW)

    def test_cli_failure_prints_no_summary_or_private_data(self):
        self.prepare()
        self.files[IMAGE] = b'{"tag": "public", "tag": "' + PRIVATE.encode() + b'"}'
        out = io.StringIO()
        with redirect_stdout(out), patch.object(sys, "argv", ["summary.py", str(IMAGE), str(REVIEW)]):
            with self.assertRaises(SystemExit) as failure:
                summary.main()
        self.assertEqual(out.getvalue(), "")
        self.assertNotIn(PRIVATE, str(failure.exception))

    def test_different_package_counts(self):
        self.syft["artifacts"].append({"name": "extra"})
        self.prepare()
        with self.assertRaisesRegex(ValueError, "counts differ"):
            summary.summarize(IMAGE, REVIEW)
