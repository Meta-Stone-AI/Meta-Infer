"""Preflight the selected optimized worker without importing CUDA in the launcher."""

import json
import os
from pathlib import Path
import socket
import subprocess


# Use the worker interpreter and CUDA's logical device order. In particular, a
# TP4 container may see host GPUs 4–7 as local 0–3, or use UUIDs in its mask.
_CUDA_PROBE = """
import json
import sys
import torch

count = torch.cuda.device_count()
caps = [torch.cuda.get_device_capability(i) for i in range(min(count, int(sys.argv[1])))]
print(json.dumps(caps))
"""


def _check_cuda(plan):
    required = plan["gpus_per_container"]
    try:
        result = subprocess.run(
            [plan["argv"][0], "-B", "-c", _CUDA_PROBE, str(required)],
            env={**os.environ, **plan["env"]},
            stdout=subprocess.PIPE,
            text=True,
            check=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        # Inherit stderr so the worker's original driver/import error is visible.
        raise ValueError(f"CUDA probe failed using {plan['argv'][0]}") from exc
    try:
        caps = json.loads(result.stdout.splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise ValueError("CUDA probe returned no valid capability list") from exc
    if len(caps) < required:
        raise ValueError(
            f"{plan['model']} {plan['role']} needs {required} visible GPUs, "
            f"found {len(caps)}. Check --gpus and CUDA_VISIBLE_DEVICES"
        )
    for index, (major, minor) in enumerate(caps):
        if (major, minor) != (12, 0):
            raise ValueError(f"{plan['model']} requires SM120, visible GPU {index} is SM{major}{minor}")


def _check_topology(plan, sysfs):
    argv = plan["argv"]
    interface = plan["env"].get("GLOO_SOCKET_IFNAME")
    if interface and interface not in {name for _, name in socket.if_nameindex()}:
        raise ValueError(f"--interface {interface} is missing in this network namespace")

    # Some containers mask sysfs. Only reject a mismatch when inventory is exposed.
    rdma = sysfs / "class/infiniband"
    if "--disaggregation-ib-device" in argv and rdma.is_dir():
        value = argv[argv.index("--disaggregation-ib-device") + 1]
        # Step5 maps each GPU to a device. HY4 and GLM use a comma-separated list.
        devices = json.loads(value).values() if value.startswith("{") else value.split(",")
        required = set(devices)
        # An exact NCCL list can include a separate HCA for GLM-5.4 prefill.
        # Prefix filters and exclusions do not identify individual devices.
        hca = plan["env"].get("NCCL_IB_HCA", "")
        if hca.startswith("="):
            required.update(item.partition(":")[0] for item in hca[1:].split(","))
        missing = required - {entry.name for entry in rdma.iterdir()}
        if missing:
            raise ValueError(f"RDMA devices missing for --ib: {', '.join(sorted(missing))}")

    nodes = sysfs / "devices/system/node"
    if "--numa-node" in argv and nodes.is_dir():
        # Both Flash profiles pass eight entries even for a four-GPU replica.
        start = argv.index("--numa-node") + 1
        requested = {int(node) for node in argv[start : start + 8]}
        missing = sorted(node for node in requested if not (nodes / f"node{node}").is_dir())
        if missing:
            raise ValueError(f"NUMA nodes missing for {plan['model']}: {missing}")


def validate_hardware(plan: dict) -> None:
    """Call after activation, before warmup or exec, for optimized workers only."""
    _check_topology(plan, Path("/sys"))
    _check_cuda(plan)
