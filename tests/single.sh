#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
: "${WEIGHTS_ROOT:?Set WEIGHTS_ROOT to the directory with both local model folders}"
for model in ${MODELS:-glm53 hy4};do
 case $model in
  glm53) weights=GLM-5.3-NVFP4; width=464;;
  hy4) weights=Hy4-NVFP4; width=432;;
  *) exit 2;;
 esac
 for role in prefill decode;do
  docker run --rm --network none --gpus all --shm-size 1g \
    -e METAINFER_KV_ROW_BYTES="$width" -e METAINFER_MODEL="$model" -e METAINFER_ROLE="$role" -v "$WEIGHTS_ROOT/$weights:/model:ro" \
    -v "$PWD/tests/single.py:/tmp/single.py:ro" --entrypoint /opt/sglang/bin/python3 \
    "${IMAGE:-metainfer:single-p1}" -u /tmp/single.py "$model" "$role"
 done
done
docker run --rm --network none -v "$PWD/tests/index_transfer.py:/tmp/index_transfer.py:ro" \
    --entrypoint /usr/bin/python3 "${IMAGE:-metainfer:single-p1}" /tmp/index_transfer.py
