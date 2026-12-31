"""Plan two four-GPU workers with independent rank-to-HCA mappings."""

import json
from pathlib import Path
import re

from engine.sglang.command import sglang
from engine.sglang.plan import address


def plan(args, model, profile, runtime):
    if not runtime:
        raise ValueError("HY4.1 Flash requires the unified image")
    if not args.trust_remote_code:
        raise ValueError("review the HY4.1 Flash checkpoint, then pass --trust-remote-code")
    if not Path(args.model_path).is_absolute():
        raise ValueError("use an absolute --model-path inside the container")
    fixed = ("port", "numa", "replica", "rank", "prefill_host", "decode_host", "gid_index")
    if any(getattr(args, key) is not None for key in fixed):
        raise ValueError("HY4.1 Flash fixes the worker ports and topology")
    host = address(args.host, "--host", worker=True)
    devices = (args.ib or "").split(",")
    if len(devices) != 2 or len(set(devices)) != 2:
        raise ValueError("HY4.1 Flash requires two distinct HCAs in --ib")
    if not all(re.fullmatch(r"[A-Za-z0-9_.-]+", name) for name in [args.interface or "", *devices]):
        raise ValueError("invalid --interface or --ib device name")

    role = args.role
    config = profile["roles"][role]
    prefill = role == "prefill"
    expected = {
        "--disaggregation-mode": [role],
        "--tp-size": ["2" if prefill else "4"],
        "--page-size": ["64"],
    }
    if prefill:
        expected.update({"--pp-size": ["2"], "--attn-cp-size": ["2"], "--ep-size": ["2"]})
    else:
        expected["--speculative-algorithm"] = [model.algorithm]
        expected["--speculative-dfly-block-size"] = [str(model.window)]
    if config["gpus"] != 4 or any(config["options"].get(k) != v for k, v in expected.items()):
        raise ValueError("incompatible HY4.1 Flash worker configuration")

    mapping = {i: devices[i % 2 if prefill else i // 2] for i in range(config["gpus"])}
    options = {
        "--model-path": [args.model_path],
        "--host": [host],
        **config["options"],
        "--trust-remote-code": [],
        "--disaggregation-ib-device": [json.dumps(mapping, separators=(",", ":"))],
    }
    env = {
        **config["env"],
        **runtime,
        "NCCL_SOCKET_IFNAME": args.interface,
        "GLOO_SOCKET_IFNAME": args.interface,
        "SGLANG_HOST_IP": host,
        "PYTHONPATH": "/app:/sgl-workspace/sglang/python",
    }
    return dict(
        model=model.name,
        release=profile["release"],
        role=role,
        gpus_per_container=config["gpus"],
        env=env,
        argv=sglang(model.name, role, options, profile["roles"]),
    )
