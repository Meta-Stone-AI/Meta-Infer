"""Exercise environment selection across the real planner and fresh Python processes."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from metainfer.__main__ import check_controls
from metainfer.env import worker_environment
from metainfer.plan import parser, resolve
from models.step5.precompile import precompile
from metainfer.worker import validate_worker

ROOT = Path(__file__).resolve().parents[1]


def preview(command, profile=None):
    args = parser().parse_args([*command.split(), "--dry-run"])
    if profile is None:
        return resolve(args)
    # Supply the JSON bytes only, keeping models.load and all validation intact.
    with patch("models.PROFILES") as profiles:
        profiles.__truediv__.return_value.read_text.return_value = json.dumps(profile)
        return resolve(args)


class LauncherEnvironment(unittest.TestCase):
    def test_dispatch_validates_the_selected_worker_not_the_launcher(self):
        args = "--model glm53 --role decode --host 192.0.2.12 --interface eth0 --ib mlx5_0"
        for inherited, expected_error in [
            ({"METAINFER_ROLE": "decode"}, "missing or unknown METAINFER_MODEL"),
            (
                {"METAINFER_MODEL": "glm53", "METAINFER_ROLE": "decode", "METAINFER_KV_ROW_BYTES": "432"},
                "METAINFER_KV_ROW_BYTES does not match",
            ),
        ]:
            with self.subTest(inherited=inherited):
                cli = subprocess.run(
                    [sys.executable, "-B", "-m", "metainfer", *args.split(), "--dry-run"],
                    cwd=ROOT,
                    env=inherited,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                env = json.loads(cli.stdout)["env"]
                self.assertEqual(env["METAINFER_MODEL"], "glm53")
                self.assertEqual(env["METAINFER_ROLE"], "decode")
                self.assertEqual(env["METAINFER_KV_ROW_BYTES"], "464")
                validate_worker(env)
                # Direct worker imports must still fail before loading engine patches.
                worker = subprocess.run(
                    [sys.executable, "-B", "-c", "import mi_runtime"],
                    cwd=ROOT,
                    env=inherited,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(worker.returncode, 0)
                self.assertIn(expected_error, worker.stderr)

    def test_router_uses_the_effective_role_setting(self):
        command = "--model hy4 --role router --prefill-host 192.0.2.10 --decode-host 192.0.2.12"
        profile = json.loads((ROOT / "models/hy4/profiles/hy4.json").read_text())
        key = "METAINFER_HY4_ROUTER"
        for inherited, role, expected in [
            ({key: "sgl-router"}, {key: "python"}, "python"),
            ({key: "python"}, {key: "sgl-router"}, "sgl-router"),
            ({key: "sgl-router"}, {key: ""}, ""),
            ({key: "sgl-router"}, {}, "sgl-router"),
        ]:
            with self.subTest(inherited=inherited, role=role), patch.dict(os.environ, inherited, clear=True):
                profile["roles"]["router"]["env"] = role
                plan = preview(command, profile)
                env = worker_environment(inherited, plan["env"])
                self.assertEqual(env[key], expected)
                if expected == "sgl-router":
                    self.assertEqual(plan["argv"][0], "/opt/sglang/bin/sgl-router")
                else:
                    self.assertIn("sglang_router.launch_router", plan["argv"])

    def test_hy4_marker_only_applies_to_hy4_prefill(self):
        inherited = {
            "METAINFER_HY4_ENABLE_PREFILL_FUSED_INDEXER": "1",
            "METAINFER_HY4_PREFILL_FUSED_INDEXER_CONTROL_FILE": "/missing/hy4-test-marker",
        }
        env = worker_environment(inherited, {})
        for model, role in [("glm53", "prefill"), ("step5", "prefill"), ("hy4", "decode")]:
            check_controls({"model": model, "role": role, "env": env})
        with self.assertRaisesRegex(ValueError, "HY4 fused prefill"):
            check_controls({"model": "hy4", "role": "prefill", "env": env})

    def test_invalid_role_settings_fail_before_launch(self):
        profile = json.loads((ROOT / "models/hy4/profiles/hy4.json").read_text())
        profile["roles"]["router"]["env"]["MI_HY4_ROUTER"] = "sgl-router"
        with self.assertRaisesRegex(ValueError, "Unknown project setting"):
            preview("--model hy4 --role router --prefill-host 192.0.2.10 --decode-host 192.0.2.12", profile)

    @patch("models.step5.precompile.subprocess.run")
    def test_step5_precompile_uses_resolved_values_without_a_foreign_kv_width(self, run):
        key = "METAINFER_STEP5_ENABLE_SELECTION_PRECOMPILE"
        plan = preview(
            "--model step5 --role prefill --host 192.0.2.10 --trust-remote-code --interface eth0 --ib a,b,c,d"
        )
        inherited = {key: "0", "METAINFER_KV_ROW_BYTES": "432"}
        precompile(plan, worker_environment(inherited, plan["env"]))
        selected = worker_environment(inherited, {**plan["env"], key: "1"})
        run.assert_not_called()
        precompile(plan, selected)
        run.assert_called_once()
        child = run.call_args.kwargs["env"]
        self.assertEqual(child[key], "1")
        self.assertEqual(child["METAINFER_MODEL"], "step5")
        self.assertNotIn("METAINFER_KV_ROW_BYTES", child)
