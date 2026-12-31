#!/usr/bin/env bash
# Run one role with the original RadixArk/Hy4.1-flash-NVFP4 checkpoint.
set -euo pipefail

usage() {
    echo "Usage: bash examples/hy41_flash.sh {prefill|decode|router} [--dry-run]" >&2
    exit 2
}

case ${1:-} in
    prefill|decode|router) role=$1 ;;
    *) usage ;;
esac
[[ $# == 1 || ( $# == 2 && $2 == --dry-run ) ]] || usage
: "${IMAGE:?Set IMAGE to the local Meta-Infer image tag}"
: "${HOST_IP:?Set HOST_IP to the host private IPv4 address}"

run=(docker run --pull=never --init)
plan=(--model hy41-flash --role "$role")
if [[ $# == 2 ]]; then
    run+=(--rm --network none -e NVIDIA_VISIBLE_DEVICES=void)
    plan+=(--dry-run)
else
    run+=(-d --name "hy41-flash-$role" --network host)
fi

if [[ $role == router ]]; then
    plan+=(--host 127.0.0.1 --prefill-host "$HOST_IP" --decode-host "$HOST_IP")
    if [[ $# == 1 ]]; then
        run+=(-e NVIDIA_VISIBLE_DEVICES=void)
    fi
else
    # Run only after reviewing the checkpoint code.
    plan+=(--trust-remote-code --host "$HOST_IP" --interface "${INTERFACE:-bond0}" --ib "${IB:-mlx5_0,mlx5_1}")
    # A dry run can validate the mounted config before any GPU is allocated.
    if [[ $# == 1 || -n ${WEIGHTS:-} ]]; then
        : "${WEIGHTS:?Set WEIGHTS to the absolute Hy4.1-flash-NVFP4 checkpoint path}"
        if [[ $WEIGHTS != /* || ! -s $WEIGHTS/config.json ]]; then
            echo "Expected an absolute path to a checkpoint with config.json" >&2
            exit 2
        fi
        run+=(-v "$WEIGHTS:/model:ro")
    fi
    if [[ $# == 1 ]]; then
        if [[ $role == prefill ]]; then
            gpus=${PREFILL_GPUS:-0,1,2,3}
        else
            gpus=${DECODE_GPUS:-4,5,6,7}
        fi
        run+=(--gpus "\"device=$gpus\"" --ipc host --ulimit memlock=-1:-1
              --device /dev/infiniband)
    fi
fi
exec "${run[@]}" "$IMAGE" "${plan[@]}"
