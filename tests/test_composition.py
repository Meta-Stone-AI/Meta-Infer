import hashlib
import json
from pathlib import Path
import unittest

from metainfer.engines import adapter
from tools.compose_public import ROOTS, validate, relocate_glm_controls


class CompositionTest(unittest.TestCase):
    def test_two_models(self):
        root = Path(__file__).resolve().parents[1] / "models"
        series = {m: json.loads((root / m / "optimizations" / f"{m}-public.json").read_text()) for m in ROOTS}
        self.assertEqual(len(validate(series)), 295)
        from tools.prepare import payload

        for model, files in series.items():
            for chain in files.values():
                for step in chain:
                    data = payload(root / model / "optimizations", step["source"]).read_bytes()
                    self.assertEqual(hashlib.sha256(data).hexdigest(), step["source_sha256"])

    def test_conflict(self):
        item = {"/opt/meta-infer/hy4-prefill/f": [{}]}
        with self.assertRaisesRegex(ValueError, "conflict"):
            validate({"hy4": item, "glm53": item})
        with self.assertRaisesRegex(ValueError, "outside"):
            validate({"glm53": {"/opt/meta-infer/glm53/sglang/../x": [{}]}})
        with self.assertRaisesRegex(ValueError, "broken"):
            validate(
                {"hy4": {"/opt/meta-infer/hy4-prefill/f": [{"output_sha256": "x"}, {"base_sha256": "y"}]}}
            )

    def test_glm_control(self):
        root = Path(__file__).resolve().parents[1]
        cfg = json.loads((root / "models/glm53/profiles/glm53.json").read_text())
        relocate_glm_controls(cfg)
        path = cfg["roles"]["prefill"]["env"]["METAINFER_GLM53_FUSED_STRIDED_MQA_BATCH_CONTROL_FILE"]
        self.assertIn(path, json.loads((root / "models/glm53/optimizations/glm53-public.json").read_text()))

    def test_unknown_engine(self):
        with self.assertRaises(ValueError):
            adapter({"engine": "unknown"})
