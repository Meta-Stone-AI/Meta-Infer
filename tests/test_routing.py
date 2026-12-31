"""Check routing, packaging and argument boundaries with no runtime installed."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from metainfer import native
from metainfer.__main__ import activate
from metainfer.plan import inventory, parser, resolve


class Routing(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({"architectures": ["ExampleForCausalLM"]}))

    def route(self, *options):
        return resolve(parser().parse_args(["--model-path", str(self.root), *options]))

    def hy4(self):
        self.config.write_text(
            json.dumps(
                {
                    "architectures": ["HYV4VLForConditionalGeneration"],
                    "num_hidden_layers": 78,
                    "hidden_size": 6144,
                    "quantization_config": {
                        "quant_method": "compressed-tensors",
                        "format": "nvfp4-pack-quantized",
                    },
                }
            )
        )

    def test_unknown_preserves_argv(self):
        options = ["--tp-size", "1", "--served-model-name", "a b;$(echo)", "--x", "--x"]
        result = self.route("--host", "127.0.0.1", "--port", "8080", "--", *options)
        self.assertEqual(result["model"], "native")
        self.assertEqual(result["argv"][-len(options) :], options)
        self.assertNotIn("--trust-remote-code", result["argv"])
        with self.assertRaisesRegex(ValueError, "no matching"):
            self.route("--mode", "optimized")

    def test_explicit_native_skips_detection(self):
        self.config.write_text("not json")
        plan = self.route("--mode", "native", "--trust-remote-code")
        self.assertIn("--trust-remote-code", plan["argv"])
        with self.assertRaises(ValueError):
            self.route("--mode", "native", "--model", "hy4")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.route()

    def test_hy4_optimization_and_rejection(self):
        self.hy4()
        worker = ["--role", "decode", "--host", "192.0.2.1", "--interface", "eth0", "--ib", "mlx5_0"]
        with patch.dict("os.environ", METAINFER_USE_UNIFIED_RUNTIME="1"):
            for mode in ["auto", "optimized"]:
                plan = self.route("--mode", mode, *worker)
                self.assertEqual(plan["model"], "hy4")
                self.assertEqual(plan["env"]["METAINFER_KV_ROW_BYTES"], "432")
                self.assertIn("DFLY", plan["argv"])
            with self.assertRaisesRegex(ValueError, "requires --role"):
                self.route()
            with self.assertRaisesRegex(ValueError, "incompatible"):
                self.route("--model", "glm53", *worker)
            with self.assertRaisesRegex(ValueError, "native arguments"):
                self.route(*worker, "--", "--tp-size", "4")
            with patch("models.PROFILES", self.root):
                with self.assertRaisesRegex(ValueError, "not packaged"):
                    self.route(*worker)

    def test_native_override_for_known_weights(self):
        self.hy4()
        plan = self.route("--mode", "native", "--", "--tp-size", "8")
        self.assertEqual(plan["model"], "native")
        self.assertNotIn("METAINFER_KV_ROW_BYTES", plan["env"])
        self.assertNotIn("DFLY", plan["argv"])

    def test_bad_quantization_falls_back_only_in_auto(self):
        self.hy4()
        config = json.loads(self.config.read_text())
        config["quantization_config"] = {"quant_method": "awq"}
        self.config.write_text(json.dumps(config))
        self.assertEqual(self.route()["mode"], "native")
        with self.assertRaisesRegex(ValueError, "quantization"):
            self.route("--model", "hy4")
        with self.assertRaisesRegex(ValueError, "no matching"):
            self.route("--mode", "optimized")

    def test_native_exec_uses_filtered_environment(self):
        plan = self.route("--", "--tp-size", "1")
        with (
            patch.dict("os.environ", METAINFER_USE_UNIFIED_RUNTIME="1", SGLANG_GLM53_SPECIAL="1"),
            patch("metainfer.native.os.execve") as execve,
        ):
            native.execute(plan, check=False)
            exe, argv, env = execve.call_args.args
            self.assertEqual(exe, "/opt/sglang/bin/python3")
            self.assertEqual(argv[3], "sglang.launch_server")
            self.assertNotIn("SGLANG_GLM53_SPECIAL", env)
            self.assertNotIn("METAINFER_USE_UNIFIED_RUNTIME", env)
            self.assertEqual(argv[-2:], ["--tp-size", "1"])

    def test_no_leakage_or_trust_override(self):
        env = native.environment(
            {"CUDA_VISIBLE_DEVICES": "1", "METAINFER_ROLE": "decode", "HY4_X": "1", "PYTHONPATH": "/app"},
            self.route()["env"],
        )
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")
        self.assertNotIn("HY4_X", env)
        self.assertNotIn("METAINFER_ROLE", env)
        self.assertNotIn("/app", env["PYTHONPATH"])
        for arg in ["--model-path=other", "--trust-remote-code", "--model_path", "--model"]:
            with self.assertRaises(ValueError):
                self.route("--", arg)
        with self.assertRaises(ValueError):
            self.route("--role", "prefill")
        with self.assertRaises(ValueError):
            activate("../../etc")

    def test_inventory_distinguishes_known_and_present(self):
        with patch("metainfer.plan.RUNTIMES", self.root):
            self.assertFalse(inventory()["native"])
            self.assertFalse(inventory()["profiles"]["step5"]["packaged"])
            (self.root / "native").mkdir()
            (self.root / "native/upstream.json").write_text("{}")
            self.assertTrue(inventory()["native"])

    def test_native_cli_before_worker_import(self):
        code = """
import sys
from metainfer.plan import parser, resolve
args = parser().parse_args(['--mode', 'native', '--model-path', 'org/model'])
assert 'org/model' in resolve(args)['argv']
assert not {'mi_runtime', 'sglang', 'torch'} & set(sys.modules)
"""
        subprocess.run([sys.executable, "-B", "-c", code], check=True)
