"""Offline checks for the GLM-5.4 checkpoint, stage selection and serving CLI."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from engine.sglang.command import sglang_check
from metainfer.hardware import _check_topology
from metainfer.plan import parser, resolve
from metainfer.serving import serve_plan
from models.detection import detect, validate_checkpoint

MODEL = "glm54-nvfp4"
RUNTIME = f"/runtimes/{MODEL}"
LEADER = "192.0.2.10"
PEER = "192.0.2.11"
DECODE = "192.0.2.12"


def worker(rank=None):
    opts = "--interface eth0 --ib mlx5_2"
    if rank is None:
        opts += f" --role decode --host {DECODE}"
    else:
        host = LEADER if rank == 0 else PEER
        opts += f",mlx5_5 --role prefill --host {host} --rank {rank} --prefill-host {LEADER}"
    return parser().parse_args(f"--model {MODEL} --trust-remote-code {opts}".split())


def value(argv, key):
    return argv[argv.index("--" + key) + 1]


class WorkerPlans(unittest.TestCase):
    @patch("metainfer.hardware.socket.if_nameindex", return_value=[(1, "eth0")])
    def test_prefill_requires_both_rdma_devices(self, _interfaces):
        for rank in (0, 1):
            with self.subTest(rank=rank), TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan = serve_plan(worker(rank))
                _check_topology(plan, root)  # Containers may mask sysfs.
                rdma = root / "class/infiniband"
                (rdma / "mlx5_2").mkdir(parents=True)
                _check_topology(serve_plan(worker()), root)
                with self.assertRaisesRegex(ValueError, "RDMA.*mlx5_5"):
                    _check_topology(plan, root)
                (rdma / "mlx5_5").mkdir()
                _check_topology(plan, root)
                (rdma / "mlx5_2").rmdir()
                with self.assertRaisesRegex(ValueError, "RDMA.*mlx5_2"):
                    _check_topology(plan, root)

    def test_stage_layout(self):
        for rank, stage in ((0, "boundary"), (1, "loop"), (None, "decode")):
            with self.subTest(stage=stage):
                plan = serve_plan(worker(rank))
                env, argv = plan["env"], plan["argv"]
                self.assertEqual(plan["gpus_per_container"], 8)
                self.assertEqual(env["PYTHONPATH"], f"/app:{RUNTIME}/{stage}:{RUNTIME}/site-packages")
                self.assertEqual(env["NCCL_SOCKET_IFNAME"], "eth0")
                self.assertEqual(env["NCCL_IB_GID_INDEX"], "3")
                self.assertEqual(env["SGLANG_PP_LAYER_PARTITION"], "26,56,24")
                self.assertEqual(value(argv, "disaggregation-ib-device"), "mlx5_2")
                self.assertEqual(value(argv, "port"), "30540")
                self.assertEqual(value(argv, "disaggregation-bootstrap-port"), "30541")
                self.assertEqual(value(argv, "model-path"), "/model")
                self.assertEqual(value(argv, "kv-cache-dtype"), "nvfp4")
                self.assertEqual(value(argv, "context-length"), "1048576")
                self.assertEqual(value(argv, "speculative-algorithm"), "EAGLE")
                self.assertEqual(value(argv, "speculative-num-draft-tokens"), "2")
                self.assertIn("--trust-remote-code", argv)
                self.assertEqual(sglang_check(argv), [argv[0], "-u", "-m", "metainfer.check", *argv[3:]])
                if rank is None:
                    self.assertEqual(env["NCCL_IB_HCA"], "mlx5_2")
                    self.assertEqual(value(argv, "dcp-size"), "4")
                    self.assertEqual(value(argv, "dcp-comm-backend"), "a2a")
                    self.assertEqual(value(argv, "max-total-tokens"), "339968")
                    self.assertIn("--disaggregation-decode-enable-radix-cache", argv)
                    self.assertNotIn("--enable-hierarchical-cache", argv)
                    self.assertNotIn("--node-rank", argv)
                else:
                    self.assertEqual(env["NCCL_IB_HCA"], "=mlx5_5")
                    self.assertEqual(value(argv, "node-rank"), str(rank))
                    self.assertEqual(value(argv, "dist-init-addr"), f"{LEADER}:30542")
                    self.assertEqual(value(argv, "max-total-tokens"), "1490944")
                    self.assertIn("--enable-hierarchical-cache", argv)
                    for key, sizes in (("tp", "4 8 4"), ("cp", "1 8 1"), ("ep", "4 8 4")):
                        i = argv.index(f"--pp-stage-{key}-sizes") + 1
                        self.assertEqual(argv[i : i + 3], sizes.split())

    def test_rank_settings_do_not_leak(self):
        a, b, d = (serve_plan(worker(rank))["env"] for rank in (0, 1, None))
        for key, owner in (
            ("METAINFER_GLM54_BOUNDARY_COLLECTIVE_MODE", a),
            ("METAINFER_GLM54_LOOP_ALL_GATHER_MODE", b),
            ("METAINFER_GLM54_DCP_REDUCE_MODE", d),
        ):
            for env in (a, b, d):
                self.assertEqual(key in env, env is owner)
        self.assertEqual(a["METAINFER_GLM54_SHARED_EXPERT_MAX_ROWS"], "6528")
        self.assertEqual(b["METAINFER_GLM54_SHARED_EXPERT_MAX_ROWS"], "8192")

    def test_invalid_worker_settings(self):
        for rank, key, invalid in (
            (0, "trust_remote_code", False),
            (0, "rank", None),
            (0, "prefill_host", PEER),
            (1, "host", LEADER),
            (0, "interface", ""),
            (1, "ib", "a,a"),
            (1, "ib", "a"),
            (None, "ib", "a,b"),
            (None, "model_path", "relative"),
            (None, "gid_index", -1),
            (None, "rank", 0),
            (None, "port", 31000),
        ):
            args = worker(rank)
            setattr(args, key, invalid)
            with self.subTest(rank=rank, key=key, value=invalid), self.assertRaises(ValueError):
                serve_plan(args)
        with self.assertRaisesRegex(ValueError, "unified"):
            serve_plan(worker(0), single=False)

    def test_router(self):
        args = parser().parse_args(
            f"--model {MODEL} --role router --host {PEER} --prefill-host {LEADER} --decode-host {DECODE}".split()
        )
        plan = serve_plan(args)
        argv = plan["argv"]
        self.assertEqual(plan["gpus_per_container"], 0)
        self.assertEqual(argv[:4], [f"{RUNTIME}/bin/sgl-router", "--model-id", "/model", "--no-tokenizer"])
        self.assertEqual(value(argv, "host"), PEER)
        self.assertEqual(value(argv, "port"), "30452")
        self.assertEqual(value(argv, "policy"), "round_robin")
        self.assertEqual(value(argv, "decode-policy"), "power_of_two")
        self.assertEqual(value(argv, "retry-max-attempts"), "1")
        for key in ("request", "stream-idle", "stale-request"):
            self.assertEqual(value(argv, key + "-timeout-secs"), "1800")
        i = argv.index("--worker-urls") + 1
        self.assertEqual(argv[i : i + 2], [f"http://{LEADER}:30540", f"http://{DECODE}:30540"])
        with patch("metainfer.native_router.check") as check:
            self.assertIsNone(sglang_check(argv))
            check.assert_called_once_with(argv)
        args.decode_host = LEADER
        with self.assertRaisesRegex(ValueError, "separate"):
            serve_plan(args)


class CheckpointDetection(unittest.TestCase):
    def test_require_complete_loop_metadata_and_mixed_precision(self):
        text = {
            "num_hidden_layers": 78,
            "hidden_size": 6144,
            "loop_prelude_layers": 26,
            "loop_layers": 28,
            "loop_coda_layers": 24,
            "loop_cycles": 2,
        }
        config = {
            "architectures": ["GlmLoopForConditionalGeneration"],
            "model_type": "glm_loop",
            "text_config": text,
            "quantization_config": {"quant_method": "modelopt_mixed", "quant_algo": "MIXED_PRECISION"},
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(config))
            self.assertEqual(detect(folder)[0], MODEL)
            validate_checkpoint(MODEL, folder)
            args = worker()
            args.model, args.dry_run, args.model_path = None, True, folder
            self.assertEqual(resolve(args)["model"], MODEL)
            invalid = [{k: v for k, v in config.items() if k != key} for key in config]
            invalid.extend({**config, "text_config": {**text, key: 1}} for key in text)
            invalid.extend(
                [
                    {
                        **config,
                        "quantization_config": {"quant_method": "modelopt_mixed", "quant_algo": "NVFP4"},
                    },
                    {
                        **config,
                        "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
                    },
                    {**config, "text_config": {**text, "quantization_config": {"quant_method": "fp8"}}},
                ]
            )
            for bad in invalid:
                with self.subTest(config=bad):
                    path.write_text(json.dumps(bad))
                    self.assertIsNone(detect(folder)[0])
                    with self.assertRaises(ValueError):
                        validate_checkpoint(MODEL, folder)
