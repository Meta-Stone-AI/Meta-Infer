"""Offline build checks for the pinned public GLM Flash FP8 base."""

import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

from tools.flash_fp8 import COMMIT, RELEASE, install
from tools.glmflash_check import audit
from tools.prepare import digest


ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "models/glm53_flash/fp8"
SOURCE = ROOT / "models/glm53_flash/optimizations"
PREFIX = "/sgl-workspace/sglang/python/sglang/"


class FlashFP8(unittest.TestCase):
    def test_source_inventory(self):
        patches = json.loads((PACK / "manifest.json").read_text())
        originals = json.loads((PACK / "original.json").read_text())
        overlays = json.loads((SOURCE / RELEASE).read_text())
        self.assertEqual(len(patches), 6)
        self.assertEqual(len(overlays), 12)
        self.assertEqual(set(originals), {p for p in overlays if p.startswith(PREFIX)})
        for target, steps in patches.items():
            self.assertTrue(target.startswith(PREFIX))
            self.assertEqual(len(steps), 1)
            self.assertEqual(digest(PACK / steps[0]["source"]), steps[0]["source_sha256"])

    def test_wrong_commit_or_missing_baseline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "expected SGLang"):
                install(root, SOURCE, PACK, "unrelated")
            with self.assertRaisesRegex(ValueError, "incompatible runtime"):
                install(root, SOURCE, PACK, COMMIT)
            self.assertFalse((root / "opt").exists())

    @unittest.skipUnless(os.getenv("METAINFER_FLASH_FP8_SOURCE_DIR"), "requires SGLang 1.0.0 tree")
    def test_replay(self):
        upstream = Path(os.environ["METAINFER_FLASH_FP8_SOURCE_DIR"])
        patches = json.loads((PACK / "manifest.json").read_text())
        originals = json.loads((PACK / "original.json").read_text())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in patches.keys() | originals.keys():
                target = root / name[1:]
                target.parent.mkdir(parents=True, exist_ok=True)
                copyfile(upstream / name.removeprefix(PREFIX), target)
            self.assertEqual(install(root, SOURCE, PACK, COMMIT)["changed"], 18)
            self.assertEqual(install(root, SOURCE, PACK, COMMIT)["changed"], 0)
            report = audit("glm53-flash-fp8", SOURCE, root=root, verify=True)
            self.assertEqual(report["blockers"], 0)
