#!/bin/bash
# Build from pinned public sources. All temporary stages remain local.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# == 0 )); then set -- --all; fi
if (( $# != 1 )); then echo "choose one variant" >&2; exit 2; fi
export METAINFER_BUILD_VARIANT=${1#--}
case "$1" in
    --base) exec bash tools/build_unified.sh ;;
    --all|--step5|--flash) variant=$1 ;;
    *) echo "usage: bash tools/build_public.sh [--all|--base|--step5|--flash]" >&2; exit 2 ;;
esac
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
single=${SINGLE:-metainfer:single-p1}
if [[ $variant != --flash ]]; then
    bash models/step5/fetch.sh "$work"
fi
IMAGE="$single" bash tools/build_unified.sh "$work"
build=(docker buildx build --network=none --load --progress=plain)
# Keep intermediate tags single-platform. For a release, retain separate Buildx
# metadata for all stages and attach the BuildKit statement to the serving index.
metadata=${METAINFER_BUILD_METADATA_DIR:-$work}
provenance=false
if [[ -n ${METAINFER_BUILD_METADATA_DIR:-} ]];then provenance=mode=min;fi
context=(python3 -B tools/build_context.py --work "$work" --stage)
if [[ $variant != --flash ]]; then
    next=${WITH_STEP5:-metainfer:with-step5}
    if [[ $variant == --step5 ]]; then next=${IMAGE:-$next}; fi
    file=models/step5/source/Dockerfile
    "${context[@]}" step5 |
        "${build[@]}" --provenance=false --metadata-file "$metadata/step5.json" --build-arg "COMPILER=$(cat base.lock)" --build-arg "SINGLE=$single" -f "$file" -t "$next" -
    single=$next
fi
if [[ $variant != --step5 ]]; then
    python3 -B models/glm54/inputs.py --output "$work/glm54"
    tag=metainfer:compat-p1
    if [[ $variant == --all ]]; then tag=metainfer:all; fi
    read -r revision version < <(python3 -B tools/build_context.py --identity "$work/.release/receipt.json")
    "${context[@]}" full |
        "${build[@]}" --provenance="$provenance" --metadata-file "$metadata/full.json" --build-context "glm54=$work/glm54" \
            --build-arg "METAINFER_REVISION=$revision" --build-arg "METAINFER_VERSION=$version" \
            --build-arg "SGLANG_BASE=$(cat base.lock)" --build-arg "SINGLE=$single" -f docker/Dockerfile.full -t "${IMAGE:-$tag}" -
fi
