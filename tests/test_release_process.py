"""Exercise release packaging failure paths without interacting with any Docker daemon."""

import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from tools.release import build_records, checksums, extract, install_outputs, make, source_revision


class ReleaseProcess(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)

    def test_uncommitted_inputs_are_not_a_release(self):
        with patch("tools.release.output", return_value=" M profiles/glm53.json"):
            (self.path / ".git").touch()
            with self.assertRaisesRegex(ValueError, "clean checkout"):
                source_revision(self.path)

    def test_archive_boundaries(self):
        file = self.path / "release.tar"
        for name, kind in (("../outside", tarfile.REGTYPE), ("inside", tarfile.SYMTYPE)):
            with self.subTest(path=name):
                with tarfile.open(file, "w") as stream:
                    item = tarfile.TarInfo(name)
                    item.type = kind
                    stream.addfile(item, io.BytesIO())
                with self.assertRaisesRegex(ValueError, "Unsupported"):
                    extract(file, self.path / "extracted")
        self.assertFalse((self.path / "outside").exists())

    def test_output_replacement_preserves_unrelated_files(self):
        stage = self.path / "new"
        dest = self.path / "dist"
        receipt = {"revision": "abc"}
        for directory in (stage, dest):
            directory.mkdir()
            (directory / "receipt.json").write_text(json.dumps(receipt))
        (dest / "operator-notes").write_text("keep")
        with self.assertRaisesRegex(ValueError, "extra files"):
            install_outputs(stage, dest, receipt)
        self.assertEqual((dest / "operator-notes").read_text(), "keep")
        with self.assertRaisesRegex(ValueError, "does not match"):
            install_outputs(stage, dest, {"revision": "def"})

    def test_release_aborts_on_failed_replay(self):
        with patch("tools.release.subprocess.Popen") as popen:
            process = popen.return_value
            process.stdout = []
            process.returncode = 3
            with self.assertRaises(subprocess.CalledProcessError):
                make(self.path, "replay", {}, self.path / "build.log")

    def test_release_requires_bound_build_metadata(self):
        digest = "sha256:" + "a" * 64
        path = self.path / "full.json"
        data = {
            "containerimage.digest": digest,
            "containerimage.descriptor": {"mediaType": "application/vnd.oci.image.index.v1+json"},
            "buildx.build.provenance": {"buildType": "buildkit"},
        }
        with patch("tools.release.output", return_value=digest):
            path.write_text(json.dumps(data))
            self.assertEqual(
                build_records(self.path, {"full": "test"}, "abc")["stages"]["full"]["image_id"], digest
            )
            for key in data:
                path.write_text(json.dumps({k: v for k, v in data.items() if k != key}))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    build_records(self.path, {"full": "test"}, "abc")

    def test_deterministic_checksums(self):
        (self.path / "artifact").write_bytes(b"abc")
        checksums(self.path)
        checksums(self.path)
        self.assertEqual(
            (self.path / "SHA256SUMS").read_text(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  artifact\n",
        )
