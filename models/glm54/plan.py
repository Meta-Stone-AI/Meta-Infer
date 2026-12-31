"""Select an isolated SGLang tree for each GLM-5.4 worker."""

from pathlib import Path

from engine.sglang.command import sglang
from engine.sglang.plan import address, configure_worker

ROOT = "/runtimes/glm54-nvfp4"
ROUTER = ROOT + "/bin/sgl-router"


def plan(args, model, profile, runtime):
    if not runtime:
        raise ValueError("GLM-5.4 requires the unified image")
    if not args.trust_remote_code:
        raise ValueError("review the GLM-5.4 checkpoint, then pass --trust-remote-code")
    if not Path(args.model_path).is_absolute():
        raise ValueError("use an absolute --model-path inside the container")
    role = args.role
    prefill = role == "prefill"
    if any(x is not None for x in (args.port, args.numa, args.replica, args.decode_host)):
        raise ValueError("GLM-5.4 fixes worker ports and topology")
    if not prefill and (args.rank is not None or args.prefill_host is not None):
        raise ValueError("--rank and --prefill-host apply only to prefill workers")
    host = address(args.host, "--host", worker=True)
    cfg = profile["roles"][role]
    env = {**cfg["env"], **runtime}
    network = {}
    configure_worker(args, role, host, cfg, network, env)
    devices = args.ib.split(",")
    if prefill:
        if len(devices) != 2 or devices[0] == devices[1]:
            raise ValueError("prefill requires two distinct HCAs in --ib (Mooncake,NCCL)")
        # Rank 0 owns both boundary stages. Rank 1 repeats the middle 28 layers twice.
        stage = ("boundary", "loop")[args.rank]
        env.update(cfg["rank_env"][str(args.rank)])
        env["NCCL_IB_HCA"] = "=" + devices[1]
    else:
        if len(devices) != 1:
            raise ValueError("decode requires one HCA in --ib")
        stage = "decode"
    env["PYTHONPATH"] = f"/app:{ROOT}/{stage}:{ROOT}/site-packages"

    expected = {
        "--disaggregation-mode": [role],
        "--kv-cache-dtype": ["nvfp4"],
        "--speculative-algorithm": [model.algorithm],
        "--speculative-num-draft-tokens": [str(model.window)],
        "--tp-size": ["4" if prefill else "8"],
        "--pp-size": ["3" if prefill else "1"],
    }
    if prefill:
        expected.update(
            {
                "--nnodes": ["2"],
                "--pp-stage-tp-sizes": ["4", "8", "4"],
                "--pp-stage-cp-sizes": ["1", "8", "1"],
                "--pp-stage-ep-sizes": ["4", "8", "4"],
            }
        )
    else:
        expected["--dcp-size"] = ["4"]
    if cfg["gpus"] != 8 or any(cfg["options"].get(k) != v for k, v in expected.items()):
        raise ValueError("incompatible GLM-5.4 worker configuration")

    options = {
        "--model-path": [args.model_path],
        "--host": [host],
        "--port": [str(cfg["port"])],
    }
    # Keep the release argument order so generated commands can be compared directly.
    for key, values in cfg["options"].items():
        options[key] = values
        if key == "--nnodes":
            options["--node-rank"] = network["--node-rank"]
            options["--dist-init-addr"] = network["--dist-init-addr"]
        elif key == "--disaggregation-bootstrap-port":
            options["--trust-remote-code"] = []
        elif key == "--disaggregation-transfer-backend":
            options["--disaggregation-ib-device"] = [devices[0]]
    return dict(
        model=model.name,
        release=profile["release"],
        role=role,
        gpus_per_container=cfg["gpus"],
        env=env,
        argv=sglang(model.name, role, options, profile["roles"]),
    )


def router_command(options):
    # The bundled router discovers each worker's role and bootstrap port.
    args = [
        ROUTER,
        "--model-id",
        *options["--model-path"],
        "--no-tokenizer",
        "--host",
        *options["--host"],
        "--port",
        *options["--port"],
        "--worker-urls",
        options["--prefill"][0],
        options["--decode"][0],
    ]
    for key, values in options.items():
        if key not in {"--model-path", "--host", "--port", "--prefill", "--decode", "--no-tokenizer"}:
            args.extend([key, *values])
    return args
