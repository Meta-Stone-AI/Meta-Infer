"""Negative controls for image identity, profiles, shared patches and links."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.check_release_image import verify
from tools.release_receipt import ROOT, expected_image, revision


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class TestReleaseReceipt(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.profile = self.root / "app/profiles/glm53.json"
        put(self.profile, {"enable": 1})
        digest = hashlib.sha256(self.profile.read_bytes()).hexdigest()
        self.expected = {
            "receipt": {"version": "1.1.0-rc.1", "revision": "a" * 40, "inputs": {"profile": digest}},
            "app": {"profiles/glm53.json": digest},
            "links": {"/op": "/kernel"},
            "outputs": {"pd": {"/op": digest}, "dsv41-flash": {"/dsv": digest}},
        }
        put(self.root / "app/receipt.json", self.expected["receipt"])
        put(self.root / "app/single-receipts.json", self.expected["outputs"]["pd"])
        for bundle, files in self.expected["outputs"].items():
            path = self.root / "runtimes" / bundle
            put(path / "files.json", {k: [None, v] for k, v in files.items()})
            put(path / "links.json", self.expected["links"] if bundle == "pd" else {})

    def test_image_content_must_match_checkout(self):
        verify(self.root, self.expected)
        put(self.profile, {"enable": 0})
        with self.assertRaisesRegex(ValueError, "profiles/glm53.json"):
            verify(self.root, self.expected)

    def test_declared_receipt_and_extra_file(self):
        put(self.root / "app/models/.env", "fixture")
        with self.assertRaisesRegex(ValueError, "models/.env"):
            verify(self.root, self.expected)
        self.expected["receipt"]["inputs"]["profile"] = "different"
        with self.assertRaisesRegex(ValueError, "source inputs"):
            verify(self.root, self.expected)

    def test_runtime_history_and_test_keys(self):
        for path in (
            "shared/sgl-workspace/sglang/.git",
            "shared/sgl-workspace/sgl-nvidia-mega/.git",
            "shared/opt/sglang/lib/python3.12/site-packages/tornado/test/test.key",
            "glm53-flash-fp8/opt/sglang/lib/python3.12/site-packages/tornado/test/test.key",
        ):
            with self.subTest(path=path):
                file = self.root / "runtimes" / path
                put(file, "test fixture")
                with self.assertRaisesRegex(ValueError, "unexpected runtime file"):
                    verify(self.root, self.expected)
                file.unlink()

    def test_overlay_and_link_must_match(self):
        for path, label in (
            ("pd/links", "operator links"),
            ("pd/files", "pd outputs"),
            ("dsv41-flash/files", "dsv41-flash outputs"),
        ):
            with self.subTest(path=path):
                file = self.root / f"runtimes/{path}.json"
                original = file.read_bytes()
                put(file, {})
                with self.assertRaisesRegex(ValueError, label):
                    verify(self.root, self.expected)
                file.write_bytes(original)

    def test_release_version_and_gitless_export(self):
        marker = self.root / ".git_archival.txt"
        marker.write_text("$Format:%H$")
        self.assertEqual(revision(self.root), "unknown")
        marker.write_text("b" * 40)
        self.assertEqual(revision(self.root), "b" * 40)
        version = (ROOT / "VERSION").read_text().strip()
        actual = subprocess.check_output(
            [sys.executable, "-B", "-m", "metainfer", "--version"], text=True, cwd=ROOT
        )
        self.assertEqual(actual.strip(), f"Meta-Infer {version}")

    def test_all_profiles_and_operators_in_identity(self):
        expected = expected_image(ROOT)
        app = expected["app"]
        self.assertEqual(
            {k for k in app if k.startswith("profiles/")},
            {"profiles/" + p.name for p in (ROOT / "models").glob("*/profiles/*.json")},
        )
        self.assertIn("models/step5/warm_selection.py", app)
        self.assertIn("metainfer/worker.py", app)
        self.assertTrue(expected["links"])
        for target, link in expected["links"].items():
            self.assertEqual(expected["outputs"]["pd"][target], app[link.removeprefix("/app/")])
        base = expected_image(ROOT, "base")
        self.assertNotIn("models/step5/warm_selection.py", base["app"])
        self.assertNotIn("profiles/step5.json", base["app"])
        self.assertNotIn("profiles/glm53-flash-fp8.json", base["app"])
