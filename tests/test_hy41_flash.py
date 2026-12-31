"""CPU checks for the HY4.1 Flash NVFP4 checkpoint and its colocated workers."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from metainfer.plan import parser, resolve
from metainfer.serving import serve_plan
from models.detection import detect, validate_checkpoint


HOST = "192.0.2.12"


def worker(role):
    return parser().parse_args(
        f"--model hy41-flash --role {role} --host {HOST} --interface bond0 "
        "--ib mlx5_0,mlx5_1 --trust-remote-code".split()
    )


def value(argv, flag):
    return argv[argv.index("--" + flag) + 1]


class HY41Flash(unittest.TestCase):
    def test_worker_topology(self):
        for role, layout, port in (("prefill", "0101", "32151"), ("decode", "0011", "32152")):
            with self.subTest(role=role):
                plan = serve_plan(worker(role))
                argv = plan["argv"]
                env = plan["env"]
                self.assertEqual(plan["gpus_per_container"], 4)
                self.assertEqual(env["METAINFER_ROLE"], role)
                self.assertEqual(env["METAINFER_HY41_FLASH_PACK_KV"], "1")
                self.assertEqual(env["NCCL_SOCKET_IFNAME"], "bond0")
                self.assertEqual(env["SGLANG_HOST_IP"], HOST)
                self.assertNotIn("METAINFER_KV_ROW_BYTES", env)
                self.assertEqual(value(argv, "host"), HOST)
                self.assertEqual(value(argv, "port"), port)
                self.assertEqual(value(argv, "disaggregation-bootstrap-port"), "32250")
                self.assertEqual(value(argv, "disaggregation-mode"), role)
                self.assertEqual(value(argv, "kv-cache-dtype"), "fp8_e4m3")
                self.assertEqual(value(argv, "quantization"), "modelopt_fp4")
                self.assertEqual(
                    json.loads(value(argv, "disaggregation-ib-device")),
                    {str(i): f"mlx5_{dev}" for i, dev in enumerate(layout)},
                )
                if role == "prefill":
                    for flag in ("tp-size", "pp-size", "ep-size", "attn-cp-size"):
                        self.assertEqual(value(argv, flag), "2")
                    self.assertNotIn("--speculative-algorithm", argv)
                else:
                    self.assertEqual(value(argv, "tp-size"), "4")
                    self.assertEqual(value(argv, "speculative-algorithm"), "DFLY")
                    self.assertEqual(value(argv, "speculative-dfly-block-size"), "5")

    def test_colocated_router_is_opt_in(self):
        args = parser().parse_args(
            f"--model hy41-flash --role router --prefill-host {HOST} --decode-host {HOST}".split()
        )
        plan = serve_plan(args)
        self.assertEqual(plan["gpus_per_container"], 0)
        argv = plan["argv"]
        self.assertEqual(argv[0], "/opt/sglang/bin/sgl-router")
        self.assertEqual(value(argv, "port"), "32153")
        self.assertEqual(value(argv, "chat-routing"), "legacy")
        self.assertEqual(value(argv, "shutdown-drain-secs"), "0")
        self.assertEqual(value(argv, "request-timeout-secs"), "1200")
        i = argv.index("--worker-urls") + 1
        self.assertEqual(argv[i : i + 2], [f"http://{HOST}:32151", f"http://{HOST}:32152"])
        args.model = "step5"
        with self.assertRaisesRegex(ValueError, "separate"):
            serve_plan(args)

    def test_invalid_worker_settings(self):
        for key, invalid in (
            ("ib", "a,a"),
            ("ib", "a"),
            ("interface", ""),
            ("rank", 0),
            ("trust_remote_code", False),
            ("host", "127.0.0.1"),
            ("model_path", "relative"),
        ):
            with self.subTest(key=key, value=invalid):
                args = worker("prefill")
                setattr(args, key, invalid)
                with self.assertRaises(ValueError):
                    serve_plan(args)

    def test_checkpoint_version(self):
        config = {
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "model_type": "hy_v4_flash",
            "text_config": {"num_hidden_layers": 42, "hidden_size": 3072, "engram_fp8_embedding": False},
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
            "dfly_mtp_fusion": "fuse012",
            "dfly_enable_logit_correction": True,
            "dfly_block_size": 8,
            "dfly_sample_from_anchor": True,
            "dfly_enable_hidden_correction": False,
            "dfly_logit_correction_num_slots": 7,
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(config))
            self.assertEqual(detect(folder)[0], "hy41-flash")
            for key in config:
                if key.startswith("dfly_"):
                    with self.subTest(missing=key):
                        path.write_text(json.dumps({k: v for k, v in config.items() if k != key}))
                        self.assertIsNone(detect(folder)[0])
                        with self.assertRaises(ValueError):
                            validate_checkpoint("hy41-flash", folder)
            path.write_text(json.dumps(config))
            args = worker("decode")
            args.model, args.dry_run, args.model_path = None, True, folder
            self.assertEqual(resolve(args)["model"], "hy41-flash")
            for key, invalid in (
                ("dfly_mtp_fusion", "slot0"),
                ("dfly_enable_logit_correction", False),
                ("dfly_block_size", 5),
                ("dfly_sample_from_anchor", False),
                ("dfly_sample_from_anchor", 1),
                ("dfly_enable_hidden_correction", True),
                ("dfly_logit_correction_num_slots", 3),
                ("quantization_config", {"quant_method": "fp8"}),
            ):
                with self.subTest(key=key):
                    path.write_text(json.dumps({**config, key: invalid}))
                    self.assertIsNone(detect(folder)[0])
                    with self.assertRaises(ValueError):
                        validate_checkpoint("hy41-flash", folder)

    def test_reject_hy4_flash_even_with_modelopt_sidecar(self):
        previous = {
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "model_type": "hy_v4_flash",
            "text_config": {"num_hidden_layers": 42, "hidden_size": 3072, "engram_fp8_embedding": True},
            "dfly_mtp_fusion": "slot0",
            "dfly_enable_hidden_correction": True,
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(previous))
            path.with_name("hf_quant_config.json").write_text(
                json.dumps({"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4"}})
            )
            self.assertIsNone(detect(folder)[0])
            with self.assertRaisesRegex(ValueError, "dfly_mtp_fusion"):
                validate_checkpoint("hy41-flash", folder)


class RolePatches(unittest.TestCase):
    def test_verified_disjoint_overlays(self):
        from hashlib import sha256
        from models import package_path, registry

        root = package_path("hy41-flash") / "patches"
        common = set()
        for role in ("", *registry()["hy41-flash"].role_overlays):
            folder = root / role
            entries = json.loads((folder / "manifest.json").read_text())
            self.assertTrue(entries)
            self.assertFalse(common.intersection(entries))
            if not role:
                common.update(entries)
            for target, steps in entries.items():
                with self.subTest(role=role, target=target):
                    for step in steps:
                        data = (folder / step["source"]).read_bytes()
                        self.assertEqual(sha256(data).hexdigest(), step["source_sha256"])
