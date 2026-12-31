from pathlib import Path
import json
import os
import unittest
from unittest.mock import patch
from metainfer.plan import parser, resolve
from tools.prepare import digest, payload

ROOT = Path(__file__).resolve().parents[1]


class PublicHY4(unittest.TestCase):
    def test_payloads(self):
        root = ROOT / "models/hy4/optimizations"
        manifest = json.loads((root / "hy4-public.json").read_text())
        original = json.loads((root / "hy4.json").read_text())
        self.assertTrue(original.keys() <= manifest.keys())
        for target, steps in manifest.items():
            self.assertTrue(
                target.startswith(
                    ("/opt/meta-infer/hy4-", "/opt/sglang/", "/hy4-align/", "/opt/meta-infer/controls/hy4/")
                )
            )
            for step in steps:
                src = payload(root, step["source"])
                self.assertTrue(
                    src.is_relative_to(root) or src.is_relative_to(ROOT / "patches/common/optimizations")
                )
                self.assertIsNotNone(digest(src))
                self.assertEqual(digest(src), step["source_sha256"])

    def test_dcp4_decode(self):
        args = parser().parse_args(
            "--model hy4 --role decode --host 192.0.2.12 --interface eth0 --ib mlx5_0".split()
        )
        plan = resolve(args)
        argv = plan["argv"]
        self.assertEqual(argv[argv.index("--speculative-dfly-block-size") + 1], "4")
        self.assertEqual(argv[argv.index("--max-total-tokens") + 1], "446016")
        self.assertEqual(argv[argv.index("--max-running-requests") + 1], "32")
        self.assertEqual(plan["env"]["METAINFER_HY4_ENABLE_DCP4_OPTIMIZATIONS"], "1")
        self.assertEqual(plan["env"]["METAINFER_HY4_ENABLE_NVFP4_MLA_KV"], "1")
        self.assertEqual(plan["env"]["METAINFER_HY4_ENABLE_DFLY_DRAFT_HEAD_FP8"], "1")

    @patch.dict(os.environ, {"METAINFER_HY4_ROUTER": "sgl-router"})
    def test_native_router(self):
        args = parser().parse_args(
            "--model hy4 --role router --prefill-host 192.0.2.10 --decode-host 192.0.2.12".split()
        )
        argv = resolve(args)["argv"]
        self.assertEqual(argv[0], "/opt/sglang/bin/sgl-router")
        self.assertIn("http://192.0.2.10:31671", argv)
        self.assertIn("http://192.0.2.12:31674", argv)
        self.assertIn("hy4-experts-nvfp4", argv)
        self.assertNotIn("--pd-disaggregation", argv)
