"""Exercise worker hardware checks on CPU using real profile plans."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from metainfer.hardware import _check_topology, validate_hardware
from metainfer.plan import parser
from metainfer.serving import serve_plan


def worker(name, *args):
    request = parser().parse_args(["--model", name, *args])
    return serve_plan(request, single=not name.startswith("glm53-flash"))


def flash():
    return worker("glm53-flash-nvfp4", "--replica", "1", "--numa", "2,2,3,3,2,2,3,3")


class HardwareTest(unittest.TestCase):
    @patch("metainfer.hardware._check_topology")
    @patch("metainfer.hardware.subprocess.run")
    def test_device_mask_and_worker_environment(self, run, topology):
        plan = flash()
        run.return_value.stdout = "worker initialization\n" + json.dumps([[12, 0]] * 4)
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-a,GPU-b,GPU-c,GPU-d"):
            validate_hardware(plan)
        topology.assert_called_once()
        self.assertEqual(run.call_args.args[0][0], plan["argv"][0])
        self.assertEqual(run.call_args.args[0][-1], "4")
        env = run.call_args.kwargs["env"]
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-a,GPU-b,GPU-c,GPU-d")
        self.assertEqual(env["SGLANG_AUTO_NUMA_BIND"], "1")

    @patch("metainfer.hardware.subprocess.run")
    def test_device_errors(self, run):
        plan = worker("dsv41-flash", "--trust-remote-code")
        run.return_value.stdout = json.dumps([[12, 0]] * 7)
        with self.assertRaisesRegex(ValueError, "8 visible GPUs"):
            validate_hardware(plan)
        run.return_value.stdout = json.dumps([[12, 0]] * 7 + [[9, 0]])
        with self.assertRaisesRegex(ValueError, "GPU 7 is SM90"):
            validate_hardware(plan)
        run.side_effect = subprocess.CalledProcessError(1, "python")
        with self.assertRaisesRegex(ValueError, "CUDA probe failed"):
            validate_hardware(plan)

    @patch("metainfer.hardware.socket.if_nameindex", return_value=[(1, "eth0")])
    def test_worker_network(self, _interfaces):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dev in ("a", "b", "c", "d"):
                (root / "class/infiniband" / dev).mkdir(parents=True)
            args = ["--role", "decode", "--host", "192.0.2.10", "--interface", "eth0"]
            step = worker("step5", *args, "--ib", "a,b,c,d", "--trust-remote-code")
            hy = worker("hy4", *args, "--ib", "a,d")
            for plan in (step, hy):
                _check_topology(plan, root)
            (root / "class/infiniband/d").rmdir()
            for plan in (step, hy):
                with self.assertRaisesRegex(ValueError, "RDMA.* d"):
                    _check_topology(plan, root)
            hy["env"]["GLOO_SOCKET_IFNAME"] = "eth1"
            with self.assertRaisesRegex(ValueError, "eth1"):
                _check_topology(hy, root)

    def test_numa_map(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = flash()
            _check_topology(plan, root)
            (root / "devices/system/node/node2").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "NUMA.*3"):
                _check_topology(plan, root)
            (root / "devices/system/node/node3").mkdir()
            _check_topology(plan, root)
