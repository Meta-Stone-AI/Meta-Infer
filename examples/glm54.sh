#!/usr/bin/env bash
# Run once per role. The two prefill hosts use RANK=0 and RANK=1.
set -euo pipefail

usage() {
    echo "Usage: bash examples/glm54.sh {prefill|decode|router} [--dry-run|--check]" >&2
    exit 2
}

case ${1:-} in
    prefill|decode|router) role=$1 ;;
    *) usage ;;
esac
[[ $# == 1 || ( $# == 2 && ( $2 == --dry-run || $2 == --check ) ) ]] || usage
: "${IMAGE:?Set IMAGE to the local Meta-Infer image tag}"
: "${HOST_IP:?Set HOST_IP to the local private IPv4 address}"

plan=(--model glm54-nvfp4 --role "$role" --host "$HOST_IP")
name="glm54-$role"
if [[ $role == prefill || $role == router ]]; then
    plan+=(--prefill-host "${PREFILL_HOST:?Set PREFILL_HOST to the rank 0 IPv4 address}")
fi
if [[ $role == prefill ]]; then
    [[ ${RANK:-} == 0 || ${RANK:-} == 1 ]] || { echo "Set RANK to 0 or 1" >&2; exit 2; }
    name+="-$RANK"
    plan+=(--rank "$RANK")
fi

run=(docker run --pull=never --init)
if [[ $# == 2 ]]; then
    run+=(--rm --network none)
    if [[ $2 == --check && $role != router ]]; then
        run+=(--gpus "${GPUS:-1}" --shm-size=1g)
    else
        run+=(-e NVIDIA_VISIBLE_DEVICES=void)
    fi
    plan+=("$2")
else
    run+=(-d --name "$name" --network host)
fi

if [[ $role == router ]]; then
    plan+=(--decode-host "${DECODE_HOST:?Set DECODE_HOST to the decode IPv4 address}")
    if [[ $# == 1 ]]; then
        run+=(-e NVIDIA_VISIBLE_DEVICES=void)
    fi
else
    if [[ ${TRUST_REMOTE_CODE:-} != 1 ]]; then
        echo "Review the GLM-5.4 checkpoint code, then set TRUST_REMOTE_CODE=1" >&2
        exit 2
    fi
    # Mooncake uses the first HCA. Prefill reserves the second HCA for NCCL.
    devices=mlx5_0
    if [[ $role == prefill ]]; then
        devices=mlx5_0,mlx5_1
    fi
    plan+=(--trust-remote-code --interface "${INTERFACE:-bond0}" --ib "${IB:-$devices}"
           --gid-index "${GID_INDEX:-3}")
    if [[ $# == 1 || -n ${WEIGHTS:-} ]]; then
        : "${WEIGHTS:?Set WEIGHTS to the absolute GLM-5.4-NVFP4 checkpoint path}"
        if [[ $WEIGHTS != /* || ! -s $WEIGHTS/config.json ]]; then
            echo "Expected an absolute path to a checkpoint with config.json" >&2
            exit 2
        fi
        run+=(-v "$WEIGHTS:/model:ro")
    fi
    if [[ $# == 1 ]]; then
        run+=(--gpus all --ipc host --ulimit memlock=-1:-1 --ulimit nofile=65536:65536
              --device /dev/infiniband)
    fi
fi
exec "${run[@]}" "$IMAGE" "${plan[@]}"
