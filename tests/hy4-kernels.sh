#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export IMAGE=${IMAGE:-metainfer:hy4-public-w5}
docker run --rm --init --network none --gpus "${GPUS:-1}" \
    -e PYTHONPATH=/opt/meta-infer/hy4-prefill -e METAINFER_HY4_IHC_DECODE_POLICY=mode \
    -e METAINFER_HY4_IHC_LIB_PATH=/opt/meta-infer/hy4-official/hpc_ihc_sm120.so \
    -v "$PWD/tests/gpu:/checks:ro" --entrypoint /opt/sglang/bin/python3 "$IMAGE" -u /checks/hy4_public_ihc.py
bash tests/gpu/run.sh hy4
