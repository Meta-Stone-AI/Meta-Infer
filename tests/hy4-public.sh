#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
image=${IMAGE:-metainfer:hy4-public-w5}
base=(docker run --rm --init --network none --hostname localhost --shm-size=1g)
worker=("${base[@]}" --gpus "${GPUS:-1}")
leader=192.0.2.10
decoder=192.0.2.12
network=(--interface eth0 --ib mlx5_0)
"${base[@]}" -e NVIDIA_VISIBLE_DEVICES=void "$image" --model hy4 --role router --prefill-host "$leader" --decode-host "$decoder" --check
for rank in 0 1;do
 "${worker[@]}" "$image" --model hy4 --role prefill --host "192.0.2.1$rank" --rank "$rank" --prefill-host "$leader" "${network[@]}" --check
done
"${worker[@]}" "$image" --model hy4 --role decode --host "$decoder" "${network[@]}" --check
for role in prefill decode;do
 "${worker[@]}" -v "$PWD/tests/hy4_import.py:/tmp/hy4_import.py:ro" --entrypoint /opt/sglang/bin/python3 "$image" -u /tmp/hy4_import.py "$role"
done
