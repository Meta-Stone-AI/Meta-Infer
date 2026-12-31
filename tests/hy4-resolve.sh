#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${WEIGHTS:?Set WEIGHTS to a reviewed local HY4 model directory}"
test -s "$WEIGHTS/config.json"
for role in prefill decode;do
 docker run --rm --network none --gpus all -v "$WEIGHTS:/model:ro" \
   -v "$PWD/tests/check_hy4_resolution.py:/tmp/resolve.py:ro" --entrypoint /opt/sglang/bin/python3 \
   "${IMAGE:-metainfer:hy4-public-w5}" -u /tmp/resolve.py "$role"
done
