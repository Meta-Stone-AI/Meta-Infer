"""Project environment validation at the boundary with engine processes."""

import unittest

from metainfer.env import getenv, is_retired, worker_environment
from metainfer.env_names import PROJECT_KEYS
from metainfer.native import environment as native_environment
from metainfer.plan import parser, resolve


class EnvironmentTests(unittest.TestCase):
    def test_worker_rejects_unregistered_plan_keys_and_drops_private_input(self):
        for key in ("MI_ROLE", "SGLANG_GLM53_QPREP_DIRECT", "MI_MODEL", "QCOMM"):
            with self.subTest(key=key):
                self.assertEqual(worker_environment({key: "1"}, {}), {})
                with self.assertRaisesRegex(ValueError, "Unknown project setting"):
                    worker_environment({}, {key: "1"})
        self.assertIsNone(getenv("METAINFER_ROLE", source={"MI_ROLE": "prefill"}))
        with self.assertRaisesRegex(ValueError, "Unknown project setting"):
            worker_environment({}, {"METAINFER_UNKNOWN": "1"})

    def test_plan_wins_including_empty_strings(self):
        plan = dict.fromkeys(PROJECT_KEYS, "")
        inherited = dict.fromkeys(PROJECT_KEYS, "1")
        self.assertEqual(worker_environment(inherited, plan), plan)
        self.assertEqual(getenv("METAINFER_ROLE", "decode", source=plan), "")

    def test_native_isolation(self):
        upstream = {
            "CUDA_VISIBLE_DEVICES": "2",
            "NCCL_DEBUG": "INFO",
            "SGLANG_STEP5_QUANTIZE_BF16_MOE": "1",
            "SGLANG_PP_LAYER_PARTITION": "18,21,21,18",
        }
        private = dict.fromkeys([*PROJECT_KEYS, "MI_MODEL", "QCOMM"], "1")
        self.assertEqual(native_environment(private | upstream, {}), upstream)

    def test_role_and_flash_boundaries(self):
        for role, flag in (("prefill", "0"), ("decode", "1")):
            args = [
                "--model",
                "glm53",
                "--role",
                role,
                "--host",
                "192.0.2.10",
                "--interface",
                "eth0",
                "--ib",
                "mlx5_0",
                "--dry-run",
            ]
            if role == "prefill":
                args.extend(["--prefill-host", "192.0.2.10", "--rank", "0"])
            env = resolve(parser().parse_args(args))["env"]
            self.assertEqual(env["METAINFER_GLM53_ENABLE_SPARSE_MLA_PREFILL"], flag)
            self.assertFalse(any(map(is_retired, env)))
        args = parser().parse_args(["--model", "glm53-flash-fp8", "--numa", "0,0,0,0,1,1,1,1", "--dry-run"])
        env = resolve(args)["env"]
        self.assertIn("METAINFER_GLM_FLASH_ENABLE_KDA_OWNER", env)
        self.assertEqual(worker_environment({}, env), env)
