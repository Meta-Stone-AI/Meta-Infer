"""CPU-only checkpoint metadata tests. No model modules are imported."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from models import registry
from models.detection import SIGNATURES, detect, validate_checkpoint


NVFP4 = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
FP8 = {"quant_method": "fp8", "weight_block_size": [128, 128]}
MXFP8 = {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0"}


def flash(quant):
    return {
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "text_config": {"model_type": "glm5_next_text", "num_hidden_layers": 45, "hidden_size": 4096},
        "quantization_config": quant,
    }


class CheckpointDetection(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "hy4"
        self.root.mkdir()
        self.path = self.root / "config.json"

    def write(self, config):
        self.path.write_text(json.dumps(config), encoding="utf-8")

    def test_profiles(self):
        examples = {
            "hy4": {
                "architectures": ["HYV4VLForConditionalGeneration"],
                "model_type": "hy_v4_vl",
                "num_hidden_layers": 78,
                "hidden_size": 6144,
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "format": "nvfp4-pack-quantized",
                },
            },
            "glm53": {
                "architectures": ["GlmMoeDsaForCausalLM"],
                "model_type": "glm_moe_dsa",
                "num_hidden_layers": 78,
                "hidden_size": 6144,
                "quantization_config": NVFP4,
            },
            "glm53-flash-nvfp4": flash(NVFP4),
            "glm53-flash-fp8": flash(FP8),
            "step5": {
                "architectures": ["Step5ForConditionalGeneration"],
                "text_config": {"num_hidden_layers": 92, "quantization_config": NVFP4},
            },
            "dsv41-flash": {
                "architectures": ["DeepseekV41ForCausalLM"],
                "num_hidden_layers": 40,
                "quantization_config": MXFP8,
            },
        }
        self.assertLessEqual(set(examples), set(registry()))
        self.assertLessEqual(set(examples), set(SIGNATURES))
        for profile, config in examples.items():
            with self.subTest(profile=profile):
                self.write(config)
                self.assertEqual(detect(self.root)[0], profile)
                validate_checkpoint(profile, self.root)

    def test_no_filename_guess_or_remote_code(self):
        self.assertIsNone(detect(self.root)[0])
        (self.root / "model.py").write_text("raise AssertionError()")
        self.write(
            {
                "architectures": ["OtherModel"],
                "_name_or_path": "HYV4",
                "auto_map": {"AutoConfig": "model.Config"},
            }
        )
        self.assertIsNone(detect(self.root)[0])
        with self.assertRaisesRegex(ValueError, "architecture"):
            validate_checkpoint("hy4", self.root)

    def test_quantization_and_shape(self):
        conflict = flash(NVFP4)
        conflict["text_config"]["quantization_config"] = FP8
        wrong_size = flash(NVFP4)
        wrong_size["text_config"]["hidden_size"] = 8192
        for config in [
            conflict,
            wrong_size,
            flash({"quant_method": "awq"}),
            dict(flash(NVFP4), model_type="other"),
            dict(flash(NVFP4), architectures=["A", "B"]),
        ]:
            with self.subTest(config=config):
                self.write(config)
                self.assertIsNone(detect(self.root)[0])
                with self.assertRaises(ValueError):
                    validate_checkpoint("glm53-flash-nvfp4", self.root)
        self.write(flash(FP8))
        with self.assertRaisesRegex(ValueError, "nvfp4"):
            validate_checkpoint("glm53-flash-nvfp4", self.root)

    def test_ambiguous_checkpoint_requires_explicit_profile(self):
        config = flash(None)
        config["kv_cache_dtype"] = "fp8"
        self.write(config)
        self.assertIsNone(detect(self.root)[0])
        validate_checkpoint("glm53-flash-nvfp4", self.root)
        self.write(
            {
                "architectures": ["DeepseekV4ForCausalLM"],
                "num_hidden_layers": 40,
                "quantization_config": MXFP8,
            }
        )
        self.assertIsNone(detect(self.root)[0])

    def test_invalid_config(self):
        for content in ["{}", "null", "[]", "{broken"]:
            self.path.write_text(content)
            with self.assertRaises(ValueError):
                detect(self.root)
            with self.assertRaises(ValueError):
                validate_checkpoint("step5", self.root)
