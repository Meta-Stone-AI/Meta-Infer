"""Render SGLang arguments without importing torch or contacting a cluster."""

import argparse
from pathlib import Path

from models import profile_path, registry

from . import __version__
from .env import getenv


class LauncherParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        import sys

        tokens = list(sys.argv[1:] if args is None else args)
        cut = tokens.index("--") if "--" in tokens else len(tokens)
        parsed = super().parse_args(tokens[:cut], namespace)
        parsed.engine_args = tokens[cut + 1 :]
        return parsed


def parser():
    p = LauncherParser(prog="metainfer", description=__doc__, allow_abbrev=False)
    p.add_argument("--version", action="version", version=f"Meta-Infer {__version__}")
    p.add_argument(
        "--mode",
        choices=("auto", "optimized", "native"),
        default="auto",
        help="choose a runtime. Place native engine options after --",
    )
    p.add_argument(
        "--model",
        choices=sorted(registry()),
        help="explicit optimized profile, otherwise inspect --model-path",
    )
    p.add_argument(
        "--list-models", action="store_true", help="show known profiles and packaged runtimes as JSON"
    )
    p.add_argument("--role", choices=["standalone", "prefill", "decode", "router"])
    p.add_argument(
        "--model-path", default="/model", help="checkpoint directory, or upstream model ID for native serving"
    )
    p.add_argument(
        "--host",
        help="local IPv4 address, defaults to loopback for single-node and router",
    )
    p.add_argument(
        "--port",
        type=int,
        help="override the API port for a standalone worker or router",
    )
    p.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="allow reviewed checkpoint code",
    )
    flash = p.add_argument_group("GLM Flash")
    flash.add_argument("--numa", help="eight comma-separated NUMA node IDs in GPU order")
    flash.add_argument("--replica", choices=[0, 1], type=int, help="NVFP4 TP4 replica index")
    pd = p.add_argument_group("disaggregated serving")
    pd.add_argument("--rank", type=int, choices=[0, 1], help="prefill node rank")
    pd.add_argument("--prefill-host", help="rank 0 IPv4 address for workers and router")
    pd.add_argument("--decode-host", help="decode IPv4 address for the router")
    pd.add_argument("--interface", help="local NCCL and Gloo socket interface")
    pd.add_argument("--ib", help="comma-separated Mooncake HCA names")
    pd.add_argument("--gid-index", type=int, default=None, help="RoCE GID index (release default 3)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="print JSON, no dependencies or GPU needed",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="import the bundled runtime and parse its CLI",
    )
    return p


RUNTIMES = Path("/runtimes")


def inventory():
    """Report file presence independently from checkpoint and device checks."""
    packaged = RUNTIMES.is_dir()
    profiles = {}
    for name, model in registry().items():
        profile = profile_path(name).is_file()
        profiles[name] = dict(
            roles=model.roles, profile=profile, packaged=profile and (RUNTIMES / name).is_dir()
        )
    return dict(in_image=packaged, profiles=profiles, native=(RUNTIMES / "native/upstream.json").is_file())


def resolve(args):
    from .native import plan as native_plan

    if args.mode == "native":
        if args.model:
            raise ValueError("--model selects an optimization, omit it for --mode native")
        return native_plan(args, "explicit native mode")

    from models.detection import detect, validate_checkpoint

    if args.model:
        name, reason = args.model, "explicit optimized profile"
    else:
        name, reason = detect(args.model_path)
        if name is None:
            if args.mode == "optimized":
                raise ValueError(f"no matching optimization: {reason}")
            return native_plan(args, reason)

    if args.engine_args:
        raise ValueError("native arguments after -- require a native route")
    if not profile_path(name).is_file():
        raise ValueError(f"{name} is known but not packaged in this image")
    if args.model and args.role != "router" and (Path(args.model_path) / "config.json").is_file():
        validate_checkpoint(name, args.model_path)

    from .serving import serve_plan

    request = argparse.Namespace(**{**vars(args), "model": name})
    # The image layout takes precedence over inherited shell settings.
    unified = (RUNTIMES / "native").is_dir()
    preview = args.dry_run and not RUNTIMES.is_dir()
    single = unified or getenv("METAINFER_USE_UNIFIED_RUNTIME") == "1" or preview
    result = serve_plan(request, single=single)
    result.update(mode="optimized", reason=reason)
    return result
