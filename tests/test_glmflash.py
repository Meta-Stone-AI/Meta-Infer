"""Offline checks for the two GLM Flash runtime variants."""

import hashlib
import json
from models import profile_path
from pathlib import Path
import tempfile
import unittest

from models.glm53_flash import MODELS
from tools.glmflash_check import FP8, NVFP4, PREFIX, REQUIRED, audit, classify

ROOT = Path(__file__).resolve().parents[1]


class FlashContracts(unittest.TestCase):
    def test_release_profiles(self):
        self.assertEqual({m.name for m in MODELS}, {FP8, NVFP4})
        for model in MODELS:
            with self.subTest(model=model.name):
                profile = json.loads((profile_path(model.name)).read_text())
                role = profile["roles"]["standalone"]
                options = role["options"]
                self.assertEqual(role["gpus"], 8 if model.name == FP8 else 4)
                self.assertEqual(options["--tp-size"], [str(role["gpus"])])
                self.assertEqual(options["--speculative-algorithm"], [model.algorithm])
                self.assertEqual(options["--speculative-num-draft-tokens"], [str(model.window)])
                model.validate("standalone", False)
                model.validate("standalone", True)
                with self.assertRaises(ValueError):
                    model.validate("decode", False)

    def test_release_patch_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            for name, total, external in [(FP8, 12, 10), (NVFP4, 31, 9)]:
                result = audit(name, ROOT / "models/glm53_flash/optimizations", source=Path(d))
                self.assertEqual(len(result["targets"]), total)
                self.assertEqual(sum(t["status"] == "external" for t in result["targets"]), external)
                self.assertGreater(result["blockers"], 0)
                self.assertFalse(result["verified"])

    def test_overlay_and_patch_chain(self):
        chain = [
            dict(method="overlay", base_sha256=None, output_sha256="a", release_sha256=["original"]),
            dict(method="patch", base_sha256="a", output_sha256="b"),
        ]
        self.assertEqual(classify(None, chain), "add")
        self.assertEqual(classify("original", chain), "ready")
        self.assertEqual(classify("a", chain), "ready")
        self.assertEqual(classify("b", chain), "installed")
        self.assertEqual(classify("unknown", chain), "mismatch")
        self.assertEqual(classify(None, chain[1:]), "missing")

    def test_verify_uses_installed_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            operations = root / "ops"
            operations.mkdir()
            for name, expected in REQUIRED.items():
                manifest = {}
                for rel, markers in expected.items():
                    path = root / PREFIX[1:] / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    content = "\n".join(markers).encode()
                    path.write_bytes(content)
                    (operations / path.name).write_bytes(content)
                    sha = hashlib.sha256(content).hexdigest()
                    manifest[PREFIX + rel] = [
                        dict(
                            method="overlay",
                            source=path.name,
                            source_sha256=sha,
                            output_sha256=sha,
                            base_sha256=None,
                        )
                    ]
                (operations / f"{name}.json").write_text(json.dumps(manifest))
                self.assertTrue(audit(name, operations, root=root, verify=True)["verified"])
                path.write_text("drift")
                with self.assertRaisesRegex(ValueError, "incompatible runtime"):
                    audit(name, operations, root=root, verify=True)
                with self.assertRaisesRegex(ValueError, "requires --root"):
                    audit(name, operations, source=root, verify=True)


if __name__ == "__main__":
    unittest.main()
