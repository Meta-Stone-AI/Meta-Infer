# Source only from a verified checkout on a dedicated, disposable release host.
# The runner provisions these inputs read-only, outside the Git workspace.
set -euo pipefail
inputs=/opt/metainfer-ci
export METAINFER_GLM54_RUNTIME_DIR="$inputs/glm54"
export METAINFER_GLM54_SOURCE_DIR="$METAINFER_GLM54_RUNTIME_DIR/sglang"
test -d "$METAINFER_GLM54_SOURCE_DIR"
export METAINFER_DSV41_SOURCE_DIR="$inputs/base"
export METAINFER_FLASHINFER_SOURCE_DIR="$inputs/flashinfer"
export METAINFER_FLASH_FP8_SOURCE_DIR="$inputs/base"
export METAINFER_FLASH_NVFP4_SOURCE_DIR="$inputs/base"
export METAINFER_STEP5_PREVIEW_SOURCE_DIR="$inputs/python/sglang"
export METAINFER_STEP5_ARCHIVE="$inputs/preview.tar.gz"

python3 -B -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'
test -s "$METAINFER_STEP5_ARCHIVE"
test -s "$inputs/hpc.tar.gz"
docker image inspect "$(cat base.lock)" >/dev/null
if [[ -e hpc.tar.gz || -L hpc.tar.gz ]]; then
    test -f hpc.tar.gz && ! test -L hpc.tar.gz && cmp "$inputs/hpc.tar.gz" hpc.tar.gz || {
        echo "Unexpected hpc.tar.gz in the checkout." >&2
        exit 1
    }
else
    cp "$inputs/hpc.tar.gz" hpc.tar.gz
fi
