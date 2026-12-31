from ipaddress import IPv4Address
from pathlib import Path
import re

FLASH = {"glm53-flash-fp8", "glm53-flash-nvfp4"}
WORKERS = {"prefill", "decode"}


def address(value, option, worker=False):
    if value is None:
        raise ValueError(f"provide {option}")
    ip = IPv4Address(value)
    if ip.is_multicast or (worker and (ip.is_unspecified or ip.is_loopback)):
        raise ValueError(f"{option} requires a reachable unicast IPv4 address")
    return str(ip)


def configure_worker(args, role, host, config, options, env):
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", args.interface or ""):
        raise ValueError("provide --interface for NCCL and Gloo")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+(,[a-zA-Z0-9_.-]+)*", args.ib or ""):
        raise ValueError("provide --ib with comma-separated RDMA device names")
    if args.gid_index is not None and args.gid_index < 0:
        raise ValueError("--gid-index must be nonnegative")
    options["--disaggregation-ib-device"] = [args.ib]
    env.update(
        NCCL_SOCKET_IFNAME=args.interface,
        GLOO_SOCKET_IFNAME=args.interface,
        NCCL_IB_GID_INDEX=str(3 if args.gid_index is None else args.gid_index),
        NCCL_IB_HCA=args.ib,
        SGLANG_HOST_IP=host,  # Mooncake must advertise the reachable worker address.
    )
    if args.model == "hy4":
        env["NCCL_IB_HCA"] = "=" + ",".join(f"{dev}:1" for dev in args.ib.split(","))
    if role == "prefill":
        leader = address(args.prefill_host, "--prefill-host", worker=True)
        if args.rank is None or (leader == host) != (args.rank == 0):
            raise ValueError("set --rank 0 on the prefill leader and --rank 1 on its peer")
        options["--node-rank"] = [str(args.rank)]
        options["--dist-init-addr"] = [f"{leader}:{config['dist_port']}"]


def configure_router(args, roles, options):
    prefill = address(args.prefill_host, "--prefill-host", worker=True)
    decode = address(args.decode_host, "--decode-host", worker=True)
    if prefill == decode and not roles["router"].get("colocated", False):
        raise ValueError("the router expects separate prefill and decode nodes")

    def port(config):
        if "port" in config:
            return config["port"]
        return config["options"]["--port"][0]

    p = roles["prefill"]
    options["--prefill"] = [
        f"http://{prefill}:{port(p)}",
        *p["options"]["--disaggregation-bootstrap-port"],
    ]
    options["--decode"] = [f"http://{decode}:{port(roles['decode'])}"]


def plan(args, model, profile, runtime):
    if args.role == "router" and model.name != "hy4" and not runtime:
        raise ValueError("this router requires the unified image")
    if model.worker_plan is not None and args.role != "router":
        return model.worker_plan(args, model, profile, runtime)
    if runtime and model.name == "dsv41-flash":
        from models.deepseek import unified_profile

        profile = unified_profile(profile)
    roles = profile["roles"]
    role = args.role or "standalone"
    if role not in roles:
        raise ValueError(f"{args.model} requires --role {' or '.join(roles)}")
    if not Path(args.model_path).is_absolute():
        raise ValueError("use an absolute --model-path inside the container")
    if role not in WORKERS and any(x is not None for x in (args.interface, args.ib, args.gid_index)):
        raise ValueError("--interface, --ib and --gid-index apply to PD workers only")
    if args.rank is not None and role != "prefill":
        raise ValueError("--rank applies to prefill only")
    if args.prefill_host is not None and role not in {"prefill", "router"}:
        raise ValueError("--prefill-host applies to prefill and router only")
    if args.decode_host is not None and role != "router":
        raise ValueError("--decode-host applies to router only")
    if args.replica is not None and args.model != "glm53-flash-nvfp4":
        raise ValueError("--replica applies only to dual TP4")
    if args.port is not None and role in WORKERS:
        raise ValueError("PD worker ports are fixed to match the router")
    cfg = roles[role]
    port = args.port if args.port is not None else cfg["port"] + (args.replica or 0)
    if not 1 <= port <= 65535 or [str(port)] == cfg["options"].get("--prometheus-port"):
        raise ValueError("invalid or conflicting API port")
    host = address(
        args.host if role in WORKERS else args.host or "127.0.0.1",
        "--host",
        worker=role in WORKERS,
    )
    options = {
        "--model-path": [args.model_path],
        "--host": [host],
        "--port": [str(port)],
    }
    options.update(cfg["options"])
    env = dict(cfg["env"])
    if role in WORKERS:
        configure_worker(args, role, host, cfg, options, env)
    if role == "router":
        configure_router(args, roles, options)
    if args.model in FLASH:
        if not re.fullmatch(r"[0-9]+(,[0-9]+){7}", args.numa or ""):
            raise ValueError("GLM Flash requires --numa with eight GPU-local NUMA node IDs")
        options["--numa-node"] = args.numa.split(",")
    elif args.numa is not None:
        raise ValueError("--numa applies to GLM Flash only")
    if args.model == "dsv41-flash":
        if not args.trust_remote_code:
            raise ValueError("review the checkpoint code, then pass --trust-remote-code for DeepSeek")
        options["--trust-remote-code"] = []
        if not runtime:
            env["SGLANG_RELEASE_ROOT"] = "/opt/dsv41"
    elif args.trust_remote_code:
        raise ValueError("--trust-remote-code is not supported for this profile and role")
    if runtime:
        if role in WORKERS:
            from metainfer.worker import validate_layout

            validate_layout(
                model.name,
                role,
                kv_bytes=model.kv_bytes,
                page_size=int(options.get("--page-size", ["64"])[0]),
                dcp_size=int(options.get("--dcp-size", ["1"])[0]),
            )
        if role == "decode":
            algo = options["--speculative-algorithm"][0]
            key = "--speculative-dfly-block-size" if algo == "DFLY" else "--speculative-num-draft-tokens"
            window = int(options[key][0])
            if (algo, window) != (model.algorithm, model.window):
                raise ValueError("profile and registered speculative settings differ")
        env.update(runtime)
        env["PYTHONPATH"] = "/app:/sgl-workspace/sglang/python"
    from .command import sglang as command

    argv = command(args.model, role, options, roles)
    return {
        "model": args.model,
        "release": profile["release"],
        "role": role,
        "gpus_per_container": cfg["gpus"],
        "argv": argv,
        "env": env,
    }
