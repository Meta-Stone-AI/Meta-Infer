"""Rebuild the GLM Flash FP8 runtime from the pinned upstream 1.0.0 image."""

import argparse
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

if __package__:
    from .prepare import inside, prepare
else:
    from prepare import inside, prepare


COMMIT = "168f85b3a1d85935da845cef2dd7fdd777329db1"
RELEASE = "glm53-flash-fp8.json"


def install(root, source, pack, commit):
    """Stage the inherited patches and release overlays together."""
    if commit != COMMIT:
        raise ValueError(f"expected SGLang {COMMIT}, found {commit}")
    inherited = json.loads((pack / "manifest.json").read_text())
    overlays = json.loads((source / RELEASE).read_text())
    originals = json.loads((pack / "original.json").read_text())
    # Two overlays replace an entire upstream file. Require the hash of the
    # public base instead of accepting an arbitrary intermediate installation.
    replaced = {name for name, steps in overlays.items() if steps[0]["base_sha256"] is not None}
    if replaced != originals.keys() or inherited.keys() & overlays.keys():
        raise ValueError("inconsistent Flash FP8 source manifests")
    for name, steps in overlays.items():
        if len(steps) != 1 or steps[0]["method"] != "overlay":
            raise ValueError(f"expected a single frozen overlay for {name}")
        steps[0]["base_sha256"] = originals.get(name)
        steps[0].pop("release_sha256", None)

    with TemporaryDirectory() as directory:
        work = Path(directory)
        for location, spec in ((pack, inherited), (source, overlays)):
            for steps in spec.values():
                for step in steps:
                    target = inside(work, step["source"])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    copyfile(inside(location, step["source"]), target)
        combined = work / "combined.json"
        combined.write_text(json.dumps(inherited | overlays))
        report = prepare(root, combined)
        prepare(root, combined, verify=True)
    prepare(root, source / RELEASE, verify=True)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["install"])
    cli.add_argument("--source", required=True, type=Path, help="optimizations directory")
    cli.add_argument("--pack", required=True, type=Path, help="models/glm53_flash/fp8")
    args = cli.parse_args()
    print(install(Path("/"), args.source, args.pack, os.getenv("SGLANG_BUILD_COMMIT")))
