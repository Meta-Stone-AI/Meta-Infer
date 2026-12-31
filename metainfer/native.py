"""Launch the pinned upstream engine without importing any optimization code."""

import os
from pathlib import Path


def plan(args, reason):
    if args.role not in (None, "standalone"):
        raise ValueError("native serving accepts engine-specific roles only after --")
    reserved = ("rank", "prefill_host", "decode_host", "gid_index", "interface", "ib", "numa", "replica")
    if any(getattr(args, key) is not None for key in reserved):
        raise ValueError("pass native SGLang options after --, without profile options")

    model_path = Path(args.model_path)
    location = str(model_path.absolute()) if model_path.exists() else args.model_path
    options = ["--model-path", location]
    if args.host is not None:
        options.extend(["--host", args.host])
    if args.port is not None:
        options.extend(["--port", str(args.port)])
    if args.trust_remote_code:
        options.append("--trust-remote-code")
    for item in args.engine_args:
        key = item.partition("=")[0].replace("_", "-")
        if key in ("--model", "--model-path", "--trust-remote-code") or (
            key in ("--host", "--port") and key in options
        ):
            raise ValueError(f"specify {key} only before --")

    cache = "/tmp/mi-native/sglang"
    env = {
        "PYTHONPATH": "/sgl-workspace/sglang/python",
        "FLASHINFER_WORKSPACE_BASE": cache,
        "TRITON_CACHE_DIR": cache + "/triton",
        "SGLANG_CACHE_DIR": cache + "/sglang",
        "TORCH_EXTENSIONS_DIR": cache + "/torch",
        "TVM_FFI_CACHE_DIR": cache + "/ffi",
        "PYTHONNOUSERSITE": "1",
    }
    return dict(
        model="native",
        mode="native",
        engine="sglang",
        reason=reason,
        role="standalone",
        env=env,
        argv=[
            "/opt/sglang/bin/python3",
            "-u",
            "-m",
            "sglang.launch_server",
            *options,
            *args.engine_args,
        ],
    )


def environment(inherited, overrides):
    """Preserve device masks, network settings and user-supplied upstream knobs."""
    from .env import is_retired

    return {
        **{k: v for k, v in inherited.items() if not k.startswith("METAINFER_") and not is_retired(k)},
        **overrides,
    }


def execute(plan, check):
    argv = plan["argv"]
    if check:
        # Use an absolute script path so the engine never needs /app on PYTHONPATH.
        script = str(Path(__file__).with_name("check.py").resolve())
        argv = [argv[0], "-u", script, *argv[3:]]
    if Path.cwd() == Path("/app"):
        os.chdir("/")
    os.execve(argv[0], argv, environment(os.environ, plan["env"]))
