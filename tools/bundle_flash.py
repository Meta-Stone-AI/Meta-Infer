"""Build model-specific Flash deltas against the same pristine SGLang installation."""

import json
from pathlib import Path

from bundle_variant import package
from glmflash_check import FP8, NVFP4, audit
from metainfer.overlay import digest

LIBRARY_DIR = "/opt/meta-infer/glm_flash/sm12x/"
LIBRARIES = ("nvfp4_collectives.so", "owner.so", "vocab.so")


def outputs(folder, model):
    if model not in (FP8, NVFP4):
        raise ValueError(f"Unsupported Flash profile: {model}")
    result = {}
    for name, pack in ((FP8, "fp8"), (NVFP4, "nvfp4")):
        for path in (folder / pack / "manifest.json", folder / "optimizations" / f"{name}.json"):
            for target, steps in json.loads(path.read_text()).items():
                result[target] = steps[-1]["output_sha256"]
        if name == model:
            break
    return result


def build(root, inputs, folder):
    inventory = root / "runtimes/native/upstream.json"
    upstream = json.loads(inventory.read_text())
    for model in (FP8, NVFP4):
        variant = inputs / model
        audit(model, folder / "optimizations", root=variant, verify=True)
        files = outputs(folder, model)
        if model == NVFP4:
            for library in LIBRARIES:
                path = LIBRARY_DIR + library
                files[path] = digest(variant / path[1:])
        upstream.update(package(root, variant, model, files))
    inventory.write_text(json.dumps(upstream, indent=2, sort_keys=True))


if __name__ == "__main__":
    build(Path("/"), Path("/inputs"), Path("/build/models/glm53_flash"))
