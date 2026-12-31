"""Exercise frozen image entry points without installing SGLang or CUDA."""

import json
from models import profile_path
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[1]
GPU = ROOT / "tests/gpu"
IHC = "/opt/meta-infer/hy4-official/hpc_ihc_sm120.so"


def profile(model):
    return json.loads((profile_path(model)).read_text())


class LegacyCompatibility(unittest.TestCase):
    def test_public_resolution_before_engine_import(self):
        for model, key, expected in [
            ("hy4", "METAINFER_HY4_IHC_LIB_PATH", IHC),
            ("glm53", "METAINFER_INT8_ALL_REDUCE_LIB_DIR", "/opt/meta-infer/lib/int8_all_reduce"),
        ]:
            for role in ("prefill", "decode"):
                env = profile(model)["roles"][role]["env"]
                if model == "glm53":
                    env["PYTHONPATH"] = "/opt/meta-infer/glm53"  # compose_public.py
                with (
                    self.subTest(model=model, role=role),
                    patch.dict(os.environ, clear=True),
                    patch.object(sys, "argv", ["resolve.py", role]),
                    patch.object(sys, "path", sys.path.copy()),
                    patch("metainfer.plan.resolve", return_value={"env": env}),
                    patch.dict(sys.modules, {"sglang.srt.plugins": None}),
                ):
                    with self.assertRaises(ModuleNotFoundError) as stop:
                        runpy.run_path(str(ROOT / f"tests/check_{model}_resolution.py"))
                    self.assertEqual(stop.exception.name, "sglang.srt.plugins")
                    self.assertEqual(os.environ[key], expected)
                    self.assertEqual(sys.path[0], env["PYTHONPATH"])
                    if model == "hy4" and role == "prefill":
                        self.assertEqual(
                            os.environ["METAINFER_HY4_PREFILL_FUSED_INDEXER_CONTROL_FILE"],
                            "/opt/meta-infer/controls/hy4/fused_prefill_indexer.enabled",
                        )

    def test_public_hy4_import(self):
        read_text = Path.read_text
        cfg = profile("hy4")

        def read_image_file(path, *args, **kwargs):
            if str(path) == "/app/profiles/hy4.json":
                return json.dumps(cfg)
            if str(path) == "/app/hy4-public.json":
                return "{}"
            return read_text(path, *args, **kwargs)

        torch = MagicMock()
        torch.ops.load_library.side_effect = RuntimeError("stop before CUDA")
        with (
            patch.dict(os.environ, clear=True),
            patch.dict(sys.modules, {"torch": torch}),
            patch.object(sys, "argv", ["hy4_import.py", "prefill"]),
            patch.object(sys, "path", sys.path.copy()),
            patch.object(Path, "read_text", read_image_file),
            self.assertRaisesRegex(RuntimeError, "stop before CUDA"),
        ):
            runpy.run_path(str(ROOT / "tests/hy4_import.py"))
        torch.ops.load_library.assert_called_once_with(IHC)

    def test_control_path_in_packed_runtime(self):
        self.assertIn("opt/meta-infer/{controls,lib}", (ROOT / "tools/pack.sh").read_text())

    def test_gpu_imports_by_image_layout(self):
        modules = {
            name: MagicMock()
            for name in [
                "torch",
                "torch.distributed",
                "torch.nn",
                "torch.nn.functional",
                "safetensors",
                "sglang.srt.layers.activation",
                "sglang.kernels.ops.quantization.fp8_kernel",
                "sglang.srt.models",
                "sglang.srt.distributed.device_communicators",
                "metainfer_kernels.quantization.silu_fp8",
            ]
        }
        comm = modules["sglang.srt.distributed.device_communicators"]
        for unified in (False, True):

            def is_dir(path):
                return str(path) == "/runtimes/hy4" or (unified and str(path) == "/runtimes/native")

            with (
                self.subTest(unified=unified),
                patch.dict(sys.modules, modules),
                patch.object(Path, "is_dir", is_dir),
            ):
                bench = runpy.run_path(str(GPU / "bench_hy4_activation.py"))
                check = runpy.run_path(str(GPU / "fp8_numeric_check.py"))
                fused = modules["metainfer_kernels.quantization.silu_fp8"].silu_and_mul_quantize_fp8
                self.assertIs(bench["fused"], fused)
                self.assertIs(check["fused"], fused)
                self.assertIs(check["qcomm"], comm.quantized_collectives)

    def test_frozen_deepseek_collective(self):
        bench = runpy.run_path(str(GPU / "bench_ds.py"))
        source = ROOT / "models/deepseek/optimizations/src/dsv41_flash/frozen/dsv41_cp_fp8_collectives.py"
        with (
            patch.dict(os.environ, bench["DEFAULT_ENV"], clear=True),
            patch.dict(sys.modules, {"torch": MagicMock()}),
        ):
            wire = bench["load_wire"](source)
            self.assertTrue(wire._enabled())
            self.assertTrue(wire._ar_enabled())
            self.assertFalse(wire._ag_enabled())
