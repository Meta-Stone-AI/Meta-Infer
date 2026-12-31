#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${WEIGHTS:?Set WEIGHTS to a reviewed local GLM5.3 model directory}"
test -s "$WEIGHTS/config.json"
for role in prefill decode;do
 docker run --rm --network none --gpus all -v "$WEIGHTS:/model:ro" \
   -v "$PWD/tests/check_glm53_resolution.py:/tmp/resolve.py:ro" --entrypoint /opt/sglang/bin/python3 \
   "${IMAGE:-metainfer:public-hy4-glm53-1214-r2}" -u /tmp/resolve.py "$role"
done
