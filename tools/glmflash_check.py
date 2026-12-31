"""Read-only compatibility check for the two GLM Flash release manifests."""

import argparse
import json
from pathlib import Path

if __package__:
    from .prepare import digest, inside, prepare, payload
else:
    from prepare import digest, inside, prepare, payload

PREFIX = "/sgl-workspace/sglang/python/sglang/"
FP8 = "glm53-flash-fp8"
NVFP4 = "glm53-flash-nvfp4"
# These switches must be present in the actual installed implementation.
# The profile alone does not prove they have a consumer.
REQUIRED = {
    FP8: {
        "srt/layers/layer_boundary/ops.py": (
            "METAINFER_GLM_FLASH_CP_FP8_ALL_GATHER_MODE",
            "METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_MODE",
            "METAINFER_GLM_FLASH_ENABLE_KDA_OWNER",
        ),
        "srt/layers/moe/moe_runner/triton_utils/fused_moe.py": (
            "METAINFER_GLM_FLASH_ENABLE_MOE_FP8_PARTIALS",
        ),
    },
    NVFP4: {
        "srt/mem_cache/kv_cache_configurator.py": ("METAINFER_GLM_FLASH_KV_FP4",),
        "srt/layers/moe/moe_runner/flashinfer_cutlass.py": ("METAINFER_GLM_FLASH_TP4_DRAFT_NVFP4",),
    },
}


def check_sources(operations, manifest):
    """Check patch integrity, even if the root already contains the result."""
    for target, steps in manifest.items():
        if not target.startswith("/") or ".." in Path(target).parts or not steps:
            raise ValueError(f"invalid target {target}")
        for i, step in enumerate(steps):
            if step["method"] not in {"overlay", "patch"}:
                raise ValueError(f"unknown operation for {target}")
            if i and step["base_sha256"] != steps[i - 1]["output_sha256"]:
                raise ValueError(f"disconnected patch series for {target}")
            if digest(payload(operations, step["source"])) != step["source_sha256"]:
                raise ValueError(f"invalid source digest for {target}")


def classify(current, steps):
    if current == steps[-1]["output_sha256"]:
        return "installed"
    if current is None:
        return "add" if steps[0]["method"] == "overlay" and steps[0]["base_sha256"] is None else "missing"
    if any(current == step["base_sha256"] for step in steps):
        return "ready"
    if steps[0]["method"] == "overlay" and current in steps[0].get("release_sha256", []):
        return "ready"
    return "mismatch"


def audit(model, operations, *, root=None, source=None, verify=False):
    if (root is None) == (source is None) or (verify and root is None):
        raise ValueError("choose one tree; --verify requires --root")
    tree = root if root is not None else source
    if not tree.is_dir():
        raise ValueError(f"missing tree: {tree}")
    manifest = operations / f"{model}.json"
    series = json.loads(manifest.read_text())
    check_sources(operations, series)
    if verify:
        prepare(root, manifest, verify=True)
    rows = []
    for name, steps in series.items():
        if source is not None and not name.startswith(PREFIX):
            rows.append(dict(target=name, status="external"))
            continue
        rel = name.removeprefix(PREFIX) if source is not None else name[1:]
        current = digest(inside(tree, rel))
        rows.append(dict(target=name, status=classify(current, steps), sha256=current))
    if verify:
        for rel, markers in REQUIRED[model].items():
            code = inside(root, PREFIX[1:] + rel).read_text()
            for marker in markers:
                if marker not in code:
                    raise ValueError(f"{rel} lacks {marker}")
    blocked = [row for row in rows if row["status"] in {"mismatch", "missing"}]
    return dict(
        model=model,
        manifest_sha256=digest(manifest),
        targets=rows,
        blockers=len(blocked),
        scope="source" if source else "runtime",
        verified=verify,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=sorted(REQUIRED), required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--root", type=Path, help="unpacked runtime root")
    group.add_argument("--source", type=Path, help="SGLang package directory only")
    p.add_argument(
        "--optimizations",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models/glm53_flash/optimizations",
    )
    p.add_argument("--verify", action="store_true", help="require fully applied release")
    args = p.parse_args()
    try:
        report = audit(args.model, args.optimizations, root=args.root, source=args.source, verify=args.verify)
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))
    print(json.dumps(report, indent=2))
    # Source-only checks cannot certify the external hooks or CUDA environment.
    return int(report["blockers"] > 0 or args.source is not None)


if __name__ == "__main__":
    raise SystemExit(main())
