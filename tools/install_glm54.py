"""Compose three private GLM-5.4 packages without modifying the native installation."""

import argparse
import json
from pathlib import Path
import shutil

if __package__:
    from .prepare import prepare
else:
    from prepare import prepare

STAGES = ("boundary", "loop", "decode")


def install(source, patches, output):
    for stage in STAGES:
        root = output / stage
        shutil.copytree(
            source, root / "sglang", symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
        manifest = patches / f"{stage}.json"
        print(stage, prepare(root, manifest))
        prepare(root, manifest, verify=True)
    # The launcher activates shared /opt and /sgl-workspace links but no shared
    # patches. Worker PYTHONPATH selects exactly one of the packages above.
    for name in ("files", "links"):
        (output / f"{name}.json").write_text(json.dumps({}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("patches", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    install(args.source, args.patches, args.output)
