"""Validate ownership across runtime trees and verify the shared activation kernel."""

import hashlib
import json
from pathlib import Path

SITE = "/opt/sglang/lib/python3.12/site-packages/"
GLM = "/opt/meta-infer/glm53"
ROOTS = {
    "hy4": (
        "/opt/meta-infer/hy4-prefill/",
        "/opt/meta-infer/hy4-decode/",
        SITE + "flashinfer/",
        "/hy4-align/",
        "/opt/meta-infer/controls/hy4/",
    ),
    "glm53": (GLM + "/sglang/", GLM + "/flashinfer/"),
}


def validate(series):
    owners = {}
    for model, files in series.items():
        for path, chain in files.items():
            if path in owners:
                raise ValueError(f"conflict: {owners[path]} and {model} own {path}")
            if str(Path(path)) != path or ".." in Path(path).parts or not path.startswith(ROOTS[model]):
                raise ValueError(f"outside {model} tree: {path}")
            for first, second in zip(chain, chain[1:]):
                if first["output_sha256"] != second["base_sha256"]:
                    raise ValueError(f"broken chain: {path}")
            owners[path] = model
    return owners


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relocate_glm_controls(cfg):
    for worker in cfg["roles"].values():
        env = worker["env"]
        for key, value in env.items():
            if value.startswith("/sgl-workspace/sglang/python/sglang/"):
                env[key] = GLM + "/" + value.removeprefix("/sgl-workspace/sglang/python/")


def compose():
    series = {m: json.loads(Path(f"{m}-public.json").read_text()) for m in ROOTS}
    owners = validate(series)
    for path, model in owners.items():
        if sha(path) != series[model][path][-1]["output_sha256"]:
            raise ValueError(f"incompatible {model} target: {path}")
    operator = Path(SITE, "metainfer_kernels/quantization/silu_fp8.py")
    if sha(operator) != sha("/opt/meta-infer/hy4-prefill/sglang/silu_fp8.py"):
        raise ValueError("HY4 and the portable activation kernel differ")
    profile = Path("profiles/glm53.json")
    cfg = json.loads(profile.read_text())
    for role, worker in cfg["roles"].items():
        worker["env"].update(
            PYTHONPATH=GLM,
            FLASHINFER_WORKSPACE_BASE="/tmp/mi-glm53-" + role,
            TRITON_CACHE_DIR="/tmp/mi-glm53-" + role + "/triton",
        )
    relocate_glm_controls(cfg)
    profile.write_text(json.dumps(cfg, indent=2))
    print("verified", len(owners), "targets, shared HY4 kernel installed")


if __name__ == "__main__":
    compose()
