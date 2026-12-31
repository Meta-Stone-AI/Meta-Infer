#!/usr/bin/env bash
# Import each engine and parse its real CLI without opening ports or reading weights.
set -euo pipefail
image=${IMAGE:-metainfer:all}

check() {
    local -a gpu=(--gpus "${GPUS:-1}")
    if [[ $* == *"--role router"* ]]; then gpu=(-e NVIDIA_VISIBLE_DEVICES=void); fi
    echo "Checking $*"
    docker run --rm --init --network none --hostname localhost --shm-size=1g \
        "${gpu[@]}" "$image" "$@" --check
}

leader=192.0.2.10
decoder=192.0.2.12
network=(--interface eth0 --ib mlx5_0)
for model in glm53 hy4; do
    for rank in 0 1; do
        check --model "$model" --role prefill --host "192.0.2.1$rank" \
            --prefill-host "$leader" --rank "$rank" "${network[@]}"
    done
    check --model "$model" --role decode --host "$decoder" "${network[@]}"
done
for rank in 0 1; do
    check --model glm54-nvfp4 --role prefill --rank "$rank" --host "192.0.2.1$rank" \
        --prefill-host "$leader" --interface eth0 --ib mlx5_0,mlx5_1 --trust-remote-code
done
check --model glm54-nvfp4 --role decode --host "$decoder" "${network[@]}" --trust-remote-code
for model in hy4 glm53 step5 glm54-nvfp4; do
    check --model "$model" --role router --prefill-host "$leader" --decode-host "$decoder"
done
for role in prefill decode; do
    check --model step5 --role "$role" --host "$leader" --interface eth0 \
        --ib mlx5_0,mlx5_1,mlx5_2,mlx5_3 --trust-remote-code
done
check --model glm53-flash-fp8 --numa 0,0,0,0,2,2,2,2
check --model glm53-flash-nvfp4 --replica 0 --numa 0,0,0,0,0,0,0,0
check --model glm53-flash-nvfp4 --replica 1 --numa 1,1,1,1,1,1,1,1
check --model dsv41-flash --trust-remote-code
for role in prefill decode; do
    check --model hy41-flash --role "$role" --host "$leader" --interface eth0 \
        --ib mlx5_0,mlx5_1 --trust-remote-code
done
check --model hy41-flash --role router --prefill-host "$leader" --decode-host "$leader"
