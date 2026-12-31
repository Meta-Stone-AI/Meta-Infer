#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
# The outer build keeps the receipt for the full-image stage. Direct calls
# create a private scratch directory and remove it on success or failure.
if (( $# == 0 )); then
    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
elif (( $# == 1 )) && [[ -d $1 ]]; then
    work=$1
else
    echo "usage: bash tools/build_unified.sh [scratch-directory]" >&2
    exit 2
fi
work=$(cd "$work" && pwd -P)
mkdir "$work/.release"
receipt="$work/.release/receipt.json"
python3 -B tools/build_context.py --check
python3 -B tools/release_receipt.py create --variant "${METAINFER_BUILD_VARIANT:-base}" --output "$receipt"
read -r revision version < <(python3 -B tools/build_context.py --identity "$receipt")
if ! test -s hpc.tar.gz; then
    curl -fLsS --retry 3 https://codeload.github.com/Tencent/hpc-ops/tar.gz/cb43820383756d1c207402eb5f2a9706cfe25e47 -o "$work/hpc.tar.gz"
    mv "$work/hpc.tar.gz" hpc.tar.gz
fi
echo '155fb10630cab35314135dbefb2cccf82b73da3f08e78cfb696cd48131d6e1d9  hpc.tar.gz'|sha256sum -c -
base=$(cat base.lock)
if ! docker image inspect "$base" >/dev/null 2>&1;then docker pull --platform linux/amd64 "$base";fi
python3 -B tools/build_context.py --stage base --work "$work" |
    docker buildx build --network=none --load --progress=plain --provenance=false \
        --metadata-file "${METAINFER_BUILD_METADATA_DIR:-$work}/base.json" \
        --build-arg "METAINFER_REVISION=$revision" --build-arg "METAINFER_VERSION=$version" \
        --build-arg "SGLANG_BASE=$base" -f docker/Dockerfile.base -t "${IMAGE:-metainfer:single-p1}" -
