#!/usr/bin/env bash
# Run one diagnostic in a fresh, network-isolated serving container.
set -euo pipefail
image=${IMAGE:-metainfer:all}
here=$(cd "$(dirname "$0")" && pwd)
mounts=(-v "$here:/checks:ro")
case ${1:-} in
  int8-all-reduce) model=glm53; ranks=2; args=(int8_all_reduce.py) ;;
  glm53) model=glm53; ranks=1; args=(bench_glm.py) ;;
  hy4) model=hy4; ranks=1; args=(bench_hy4_activation.py) ;;
  hy4-weights)
    model=hy4; ranks=4; args=(fp8_numeric_check.py)
    : "${WEIGHTS:?Set WEIGHTS to the reviewed HY4 checkpoint directory}"
    test -s "$WEIGHTS/model.safetensors.index.json"
    mounts+=(-v "$WEIGHTS:/model:ro")
    ;;
  glm53-flash-fp8) model=$1; ranks=8; args=(bench_flash.py fp8) ;;
  glm53-flash-nvfp4) model=$1; ranks=4; args=(bench_flash.py int6) ;;
  int6-vs-fp8) model=glm53-flash-nvfp4; ranks=4; args=(bench_flash.py int6 --compare-fp8) ;;
  dsv41-scales) model=dsv41-flash; ranks=1; args=(check_ds_scales.py) ;;
  dsv41-flash) model=$1; ranks=8; args=(bench_ds.py) ;;
  *) echo "usage: $0 {int8-all-reduce|glm53|hy4|hy4-weights|glm53-flash-fp8|glm53-flash-nvfp4|int6-vs-fp8|dsv41-scales|dsv41-flash}" >&2; exit 2 ;;
esac

docker run --rm --init --network none --hostname localhost --runtime nvidia --gpus "${GPUS:-$ranks}" \
    --shm-size=4g --ulimit memlock=-1:-1 -e NCCL_SOCKET_IFNAME=lo \
    -e GLOO_SOCKET_IFNAME=lo -e OMP_NUM_THREADS=2 "${mounts[@]}" \
    --entrypoint bash "$image" -ec '
    cd /app
    /usr/bin/python3 -c "import sys; from metainfer.__main__ import activate; activate(sys.argv[1])" "$1"
    ranks=$2
    export PYTHONPATH=/app:/sgl-workspace/sglang/python
    sglang_root=/sgl-workspace/sglang/python
    if [[ $1 == hy4 ]]; then
        export METAINFER_MODEL=hy4 METAINFER_ROLE=prefill METAINFER_KV_ROW_BYTES=432
        export METAINFER_HY4_ENABLE_FUSED_SHARED_ACTIVATION_FP8=1
        export METAINFER_HY4_PREFILL_ALIGNMENT_CONTROL_FILE=/hy4-align/control/arm
        export METAINFER_QUANT_COMM_SITES=cp_rs METAINFER_QUANT_COMM_DTYPE=fp8
        export METAINFER_QUANT_COMM_GROUP_SIZE=128 METAINFER_QUANT_COMM_MIN_ROWS_CP_RS=896
    fi
    if [[ $1 == glm53 ]]; then
        export METAINFER_MODEL=glm53 METAINFER_ROLE=prefill METAINFER_KV_ROW_BYTES=464
    fi
    script=/checks/$3
    shift 3
    if [[ $script == /checks/int8_all_reduce.py && ! -d /runtimes/native ]]; then
        echo "int8-all-reduce requires the unified image" >&2
        exit 2
    fi
    if [[ $script == /checks/bench_glm.py && -d /opt/meta-infer/glm53/sglang ]]; then
        export PYTHONPATH=/opt/meta-infer/glm53
        exec /opt/sglang/bin/python3 "$script" "$PYTHONPATH/sglang"
    fi
    if [[ $ranks == 1 ]]; then
        exec python3 "$script" "$@"
    fi
    python3 -m torch.distributed.run --master-addr 127.0.0.1 --nnodes 1 --nproc-per-node "$ranks" "$script" "$@"
    if [[ $script == /checks/fp8_numeric_check.py ]]; then
        python3 /checks/fastokens_long_prompt_check.py
        python3 /checks/mooncake_fault_check.py "$sglang_root/sglang/srt/disaggregation/mooncake/conn.py"
    fi
' bash "$model" "$ranks" "${args[@]}"
