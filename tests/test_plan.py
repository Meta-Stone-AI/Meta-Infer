"""Release invariants and topology errors. No GPU, network or model required."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from metainfer.plan import parser, resolve

ROOT = Path(__file__).resolve().parents[1]
NETWORK = "--ib mlx5_0,mlx5_1 --interface eth0"
LEADER = "192.0.2.10"


def plan(flags):
    return resolve(parser().parse_args(flags.split()))


def option(result, name):
    return result["argv"][result["argv"].index("--" + name) + 1]


class Profiles(unittest.TestCase):
    def test_both_prefill_ranks(self):
        for model in ("hy4", "glm53"):
            for rank in (0, 1):
                p = plan(
                    f"--model {model} --role prefill {NETWORK} --rank {rank} "
                    f"--prefill-host {LEADER} --host 192.0.2.1{rank}"
                )
                self.assertEqual(option(p, "node-rank"), str(rank))
                self.assertEqual(option(p, "nnodes"), "2")
                self.assertTrue(option(p, "dist-init-addr").startswith(LEADER + ":"))
                self.assertEqual(option(p, "tp-size"), "4")
                self.assertEqual(option(p, "pp-size"), "4")
                self.assertEqual(p["env"]["GLOO_SOCKET_IFNAME"], "eth0")
                self.assertEqual(p["env"]["SGLANG_HOST_IP"], f"192.0.2.1{rank}")
                self.assertEqual(option(p, "disaggregation-ib-device"), "mlx5_0,mlx5_1")
                if model == "hy4":
                    self.assertEqual(p["env"]["NCCL_IB_HCA"], "=mlx5_0:1,mlx5_1:1")
                    self.assertEqual(option(p, "schedule-policy"), "uniboost")
                else:
                    self.assertEqual(p["env"]["SGLANG_PP_LAYER_PARTITION"], "18,21,21,18")

    def test_decode_isolated(self):
        glm, hy = [plan(f"--model {m} --role decode --host 192.0.2.12 {NETWORK}") for m in ("glm53", "hy4")]
        self.assertEqual(option(glm, "kv-cache-dtype"), "nvfp4")
        self.assertEqual(option(glm, "max-total-tokens"), "466944")
        self.assertEqual(option(glm, "max-running-requests"), "12")
        self.assertEqual(option(hy, "speculative-algorithm"), "DFLY")
        self.assertEqual(hy["env"]["METAINFER_HY4_ENABLE_NVFP4_MLA_KV"], "1")
        self.assertEqual(hy["env"]["METAINFER_HY4_DECODE_BACKFILL_LIMIT"], "2")
        self.assertNotIn("PYTHONPATH", glm["env"])
        self.assertNotIn("--node-rank", hy["argv"])

    def test_router(self):
        p = plan(f"--model hy4 --role router --prefill-host {LEADER} --decode-host 192.0.2.12")
        self.assertEqual(p["gpus_per_container"], 0)
        self.assertEqual(option(p, "prefill"), f"http://{LEADER}:31671")
        self.assertEqual(option(p, "decode"), "http://192.0.2.12:31674")
        self.assertIn("31672", p["argv"])

    def test_flash(self):
        fp8 = plan("--model glm53-flash-fp8 --numa 0,0,0,0,2,2,2,2")
        self.assertEqual(option(fp8, "max-total-tokens"), "1114112")
        self.assertEqual(fp8["env"]["METAINFER_GLM_FLASH_ENABLE_KDA_OWNER"], "1")
        for replica in (0, 1):
            numa = ",".join([str(replica)] * 8)
            p = plan(f"--model glm53-flash-nvfp4 --replica {replica} --numa {numa}")
            self.assertEqual(option(p, "port"), str(30590 + replica))
            self.assertEqual(p["argv"][-8:], numa.split(","))
            self.assertEqual(option(p, "tp-size"), "4")
            self.assertEqual(p["env"]["METAINFER_GLM_FLASH_KV_FP4"], "1")
            self.assertEqual(p["env"]["METAINFER_GLM_FLASH_B12X"], "0")
            self.assertEqual(p["env"]["METAINFER_GLM_FLASH_DRAFT_FP8"], "0")

    def test_deepseek(self):
        p = plan("--model dsv41-flash --trust-remote-code --port 8080")
        self.assertEqual(option(p, "speculative-algorithm"), "DSPARK")
        self.assertEqual(option(p, "port"), "8080")
        for kind, state in (("AR", "1"), ("RS", "1"), ("AG", "0")):
            self.assertEqual(p["env"][f"METAINFER_DSV41_ENABLE_CP_{kind}_QUANT"], state)

    def test_cli_redacts_unrelated_env_and_preserves_argv(self):
        path = "/weights with space/$(pwd)"
        out = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "metainfer",
                "--model",
                "dsv41-flash",
                "--model-path",
                path,
                "--trust-remote-code",
                "--dry-run",
            ],
            cwd=ROOT,
            env=dict(os.environ, PRIVATE_MARKER="never-print-me"),
            text=True,
        )
        self.assertEqual(option(json.loads(out), "model-path"), path)
        self.assertNotIn("never-print-me", out)

    def test_invalid_combinations(self):
        for case in [
            "--model glm53",
            "--model dsv41-flash",
            "--model glm53 --role router",
            "--model glm53-flash-fp8 --numa 0,1",
            "--model hy4 --role decode",
            "--model hy4 --role router --prefill-host 192.0.2.2 --decode-host 192.0.2.2",
            "--model dsv41-flash --trust-remote-code --replica 1",
            "--model dsv41-flash --trust-remote-code --port 65536",
            f"--model glm53 --role decode --host 0.0.0.0 {NETWORK}",
            f"--model hy4 --role prefill --rank 1 --host {LEADER} --prefill-host {LEADER} {NETWORK}",
        ]:
            with self.subTest(flags=case), self.assertRaises(ValueError):
                plan(case)
