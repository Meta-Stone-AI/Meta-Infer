#!/usr/bin/env bash
# Capture one existing GPU microbenchmark using an immutable local image ID.
set -euo pipefail
if (( $# != 2 )); then
    echo "usage: bash benchmarks/kernels/run.sh CHECK NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
check=$1
out=$2
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$(dirname "$out")"
mkdir "$out"
trap 'printf "%s\n" "$?" > "$out/exit-code.txt"' EXIT
{
    printf 'started_utc=%s\ncheck=%s\nimage=%s\ngpus=%s\n' \
        "$(date -u +%FT%TZ)" "$check" "${IMAGE:-metainfer:all}" "${GPUS:-default}"
    id=$(docker image inspect --format '{{.Id}}' "${IMAGE:-metainfer:all}")
    printf 'image_id=%s\n' "$id"
    IMAGE="$id" bash "$root/tests/gpu/run.sh" "$check"
} > "$out/raw.log" 2>&1
