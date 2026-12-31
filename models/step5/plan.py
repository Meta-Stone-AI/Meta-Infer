"""Step5 uses one eight-GPU node per role and a role-specific RDMA map."""

import json
import re

from engine.sglang.command import sglang
from engine.sglang.plan import address


def plan(args, model, profile, runtime):
    role = args.role
    if not runtime:
        raise ValueError("Step5 requires the optional unified build")
    if not args.trust_remote_code:
        raise ValueError("review the Step5 checkpoint, then pass --trust-remote-code")
    fixed = ("port", "numa", "replica", "rank", "prefill_host", "decode_host", "gid_index")
    if any(getattr(args, key) is not None for key in fixed):
        raise ValueError("Step5 fixes ports and node topology per role")
    host = address(args.host, "--host", worker=True)
    devices = (args.ib or "").split(",")
    if len(devices) != 4 or len(set(devices)) != 4:
        raise ValueError("Step5 requires four distinct HCAs in --ib")
    if not all(re.fullmatch(r"[A-Za-z0-9_.-]+", s) for s in [args.interface or "", *devices]):
        raise ValueError("invalid --interface or --ib device name")

    config = profile["roles"][role]
    opts = config["options"]
    expected = {
        "--disaggregation-mode": [role],
        "--speculative-algorithm": [model.algorithm],
        "--speculative-num-draft-tokens": [str(model.window)],
        "--page-size": ["64"],
    }
    if any(opts.get(key) != value for key, value in expected.items()):
        raise ValueError("incompatible Step5 worker configuration")
    if config["env"].get("METAINFER_STEP5_ENABLE_HETEROGENEOUS_PD") != "1":
        raise ValueError("Step5 requires heterogeneous KV transfer")

    mapping = {i: devices[i % 4 if role == "prefill" else i // 2] for i in range(8)}
    options = {
        "--model-path": [args.model_path],
        "--host": [host],
        **opts,
        "--trust-remote-code": [],
        "--disaggregation-ib-device": [json.dumps(mapping, separators=(",", ":"))],
    }
    env = {
        **config["env"],
        **runtime,
        "NCCL_SOCKET_IFNAME": args.interface,
        "GLOO_SOCKET_IFNAME": args.interface,
        "PYTHONPATH": "/app:/sgl-workspace/sglang/python",
    }
    return dict(
        model=model.name,
        release=profile["release"],
        role=role,
        gpus_per_container=8,
        env=env,
        argv=sglang(model.name, role, options, profile["roles"]),
    )
