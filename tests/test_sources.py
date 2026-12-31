import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.prepare import digest, prepare, payload

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [*(ROOT / "models").glob("*/optimizations"), ROOT / "patches/common/optimizations"]


class Sources(unittest.TestCase):
    def test_payloads_and_chains(self):
        used = set()
        for profile in (ROOT / "models").glob("*/profiles/*.json"):
            folder = profile.parents[1] / "optimizations"
            if not folder.exists() and profile.stem != "step5":
                continue
            if profile.stem == "step5":
                # External runtime inputs use a flat digest list instead of patch chains.
                self.assertTrue((ROOT / "models/step5/files.json").is_file())
                continue
            series = json.loads((folder / profile.name).read_text())
            self.assertTrue(series)
            for target, steps in series.items():
                self.assertTrue(target.startswith("/"))
                previous = steps[0]["base_sha256"]
                for step in steps:
                    source = payload(folder, step["source"])
                    self.assertTrue(
                        any(source.resolve().is_relative_to(directory / "src") for directory in SOURCES)
                    )
                    used.add(source)
                    self.assertEqual(digest(source), step["source_sha256"], source)
                    self.assertEqual(previous, step["base_sha256"], target)
                    previous = step["output_sha256"]
                    if step["method"] == "overlay":
                        self.assertEqual(previous, step["source_sha256"])
                    else:
                        self.assertEqual(step["method"], "patch")
        self.assertEqual(
            used,
            {
                f
                for directory in SOURCES
                for f in (directory / "src").rglob("*")
                if f.is_file() and "__pycache__" not in f.parts
            },
        )

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "manifest.json"
        (self.root / "one").write_text("one\n")
        (self.root / "two.diff").write_text("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-one\n+two\n")
        first = digest(self.root / "one")
        self.steps = [
            {
                "source": "one",
                "method": "overlay",
                "base_sha256": None,
                "source_sha256": first,
                "output_sha256": first,
            },
            {
                "source": "two.diff",
                "method": "patch",
                "base_sha256": first,
                "source_sha256": digest(self.root / "two.diff"),
                "output_sha256": hashlib.sha256(b"two\n").hexdigest(),
            },
        ]
        self.manifest.write_text(json.dumps({"/x": self.steps}))

    def test_apply_intermediate_and_verify(self):
        with self.assertRaises(ValueError):
            prepare(self.root, self.manifest, verify=True)
        for existing in (None, "one\n"):
            if existing is not None:
                (self.root / "x").write_text(existing)
            self.assertEqual(prepare(self.root, self.manifest)["changed"], 1)
            self.assertEqual(prepare(self.root, self.manifest, verify=True)["changed"], 0)
            self.assertEqual((self.root / "x").read_text(), "two\n")

    def test_reject_invalid_base_and_payload(self):
        target = self.root / "x"
        target.write_text("different version")
        with self.assertRaises(ValueError):
            prepare(self.root, self.manifest)
        self.assertEqual(target.read_text(), "different version")
        target.unlink()
        (self.root / "two.diff").write_text("unexpected")
        with self.assertRaises(ValueError):
            prepare(self.root, self.manifest)
        self.assertFalse(target.exists())

    def test_qualified_release_is_updated_and_rechecked(self):
        target = self.root / "x"
        target.write_text("older release\n")
        self.steps[0]["release_sha256"] = [digest(target)]
        self.manifest.write_text(json.dumps({"/x": self.steps}))
        with self.assertRaises(ValueError):
            prepare(self.root, self.manifest, verify=True)
        prepare(self.root, self.manifest)
        self.assertEqual(target.read_text(), "two\n")
        prepare(self.root, self.manifest, verify=True)

    def test_preflight_stops_before_first_write(self):
        self.manifest.write_text(json.dumps({"/x": self.steps, "/../escape": self.steps}))
        with self.assertRaises(ValueError):
            prepare(self.root, self.manifest)
        self.assertFalse((self.root / "x").exists())
