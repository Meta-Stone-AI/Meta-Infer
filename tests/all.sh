#!/usr/bin/env bash
# Verify the full build against the checkout in fresh CPU-only containers.
set -euo pipefail
cd "$(dirname "$0")/.."
export IMAGE=${IMAGE:-metainfer:all}
IMAGE=$("${PYTHON:-python3}" -B tools/release_receipt.py verify --image "$IMAGE" --variant all)
bash tests/native.sh
for profile in models/*/profiles/*.json; do
    model=$(basename "$profile" .json)
    manifest=/dev/null
    case "$model" in
        step5) manifest=models/step5/files.json ;;
        glm53-flash-*) manifest=models/glm53_flash/optimizations/$model.json ;;
    esac
    docker run --rm -i --network none -e NVIDIA_VISIBLE_DEVICES=void \
        --entrypoint /usr/bin/python3 "$IMAGE" -B -c '
import json
from pathlib import Path
import sys

from metainfer.__main__ import activate
from metainfer.overlay import digest
from metainfer.plan import inventory

model = sys.argv[1]
if not inventory()["profiles"][model]["packaged"]:
    raise SystemExit(f"missing profile or runtime for {model}")
activate(model)
# Shared overlays validate their contents during activation. Also check the
# complete Flash trees and the Step5 assets outside the Python package.
for name, entry in json.loads(sys.stdin.read() or "{}").items():
    expected = entry[-1]["output_sha256"] if isinstance(entry, list) else entry
    if digest(Path("/") / name) != expected:
        raise SystemExit(f"{model} failed verification at {name}")
if model == "step5":
    import runpy
    from unittest.mock import patch
    with patch.dict("sys.modules", {"torch": object()}):
        balance = runpy.run_path("/sgl-workspace/sglang/python/sglang/srt/models/step5_balance.py")
    placements = balance["_plan"]()["slots"]
    if set(map(int, placements)) != set(range(3, 91)):
        raise ValueError("missing Step5 decode layers")
    for slots in placements.values():
        balance["layout"](slots)
print(f"PASS: {model}")
' "$model" <"$manifest"
done

# Each role starts from the same immutable upstream files.
for extra in models/*/patches/{prefill,decode}/manifest.json; do
    [[ -f "$extra" ]] || continue
    package=$(dirname "$(dirname "$(dirname "$extra")")")
    role=$(basename "$(dirname "$extra")")
    for profile in "$package"/profiles/*.json; do
        docker run --rm --network none -e NVIDIA_VISIBLE_DEVICES=void \
            --entrypoint /usr/bin/python3 "$IMAGE" -B -c '
from metainfer.__main__ import activate
import sys
activate(sys.argv[1], sys.argv[2])
print("PASS:", *sys.argv[1:])
' "$(basename "$profile" .json)" "$role"
    done
done
