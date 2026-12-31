"""Activate the selected engine in the container's own writable layer."""

import json
import os
import sys
from pathlib import Path

from .env import worker_environment
from .plan import inventory, parser, resolve


def activate(model, role=None):
    from models import registry

    if model != "native" and model not in registry():
        raise ValueError("unrecognized runtime")
    root = Path("/runtimes") / model
    active = Path("/run/metainfer/active")
    if not root.is_dir():
        raise ValueError("runtime missing, run inside the serving image or use --dry-run")
    active.parent.mkdir(exist_ok=True)
    try:
        active.symlink_to(root, target_is_directory=True)
    except FileExistsError:
        if active.resolve() != root:
            raise ValueError("a different model is already active in this container")
    from .overlay import activate_files

    activate_files(root)
    if model != "native" and role in registry()[model].role_overlays:
        from .overlay import apply

        apply(root / "roles" / role)


def check_controls(plan):
    """Do not silently disable a requested prefill optimization."""
    env = plan["env"]
    # Some callers check a standalone HY4 role configuration without a model ID.
    model = plan.get("model", env.get("METAINFER_MODEL"))
    if model not in (None, "hy4") or plan["role"] != "prefill":
        return
    if env.get("METAINFER_HY4_ENABLE_PREFILL_FUSED_INDEXER") != "1":
        return
    marker = env.get("METAINFER_HY4_PREFILL_FUSED_INDEXER_CONTROL_FILE")
    if marker and not Path(marker).is_file():
        raise ValueError(f"HY4 fused prefill indexer requires {marker}")


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        if args.list_models:
            print(json.dumps(inventory(), indent=2))
            return
        plan = resolve(args)
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return
        model = plan["model"]
        print(
            f"Meta-Infer runtime={model} role={plan['role']} ({plan['reason']})", file=sys.stderr, flush=True
        )
        if model == "native":
            if not inventory()["native"]:
                raise ValueError("native runtime missing, build docker/Dockerfile.base")
            activate(model)
            from .native import execute

            return execute(plan, args.check)

        worker = plan["role"] != "router" and not args.check
        if worker and not (Path(args.model_path) / "config.json").is_file():
            raise ValueError(f"mount a local checkpoint with config.json at {args.model_path}")
        activate(model, plan["role"])
        env = worker_environment(os.environ, plan["env"])
        check_controls({**plan, "env": env})
        Path(env.get("HOME", "/root")).mkdir(parents=True, exist_ok=True)
        Path("/var/log/meta-infer").mkdir(parents=True, exist_ok=True)
        if model == "dsv41-flash" and "METAINFER_DSV41_CP_MXFP8_LOG_DIR" in env:
            Path(env["METAINFER_DSV41_CP_MXFP8_LOG_DIR"]).mkdir(parents=True, exist_ok=True)
        argv = plan["argv"]
        if args.check:
            from engine import select

            argv = select(plan["engine"]).check(argv)
            if argv is None:
                return
        elif worker:
            from models import registry
            from .hardware import validate_hardware

            validate_hardware(plan)
            before_worker = registry()[model].before_worker
            if before_worker is not None:
                before_worker(plan, env)
        os.execve(argv[0], argv, env)
    except (ValueError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
