#!/bin/bash
# Copy only runtime paths. SGLang editable installs and .pth hooks need their
# original absolute paths, so each container activates one tree at startup.
set -euo pipefail
if (( $# == 0 )); then set -- glm53 hy4 glm53-flash-fp8 glm53-flash-nvfp4 dsv41-flash; fi
for model in "$@"; do
    case "$model" in
        glm53|hy4) package=$model ;;
        glm53-flash-fp8|glm53-flash-nvfp4) package=glm53_flash ;;
        dsv41-flash) package=deepseek ;;
        *) echo "Unknown runtime: $model" >&2; exit 1 ;;
    esac
    echo "Packing $model"
    src="/inputs/$model"
    dst="/runtimes/$model"
    mkdir -p "$dst"
    (
        cd "$src"
        sources=(opt/sglang sgl-workspace/sglang/python sgl-workspace/sglang/LICENSE)
        for path in opt/python opt/meta-infer/{glm_flash,dsv41} opt/keep-so \
                    opt/meta-infer/hy4-{prefill,decode,official} opt/meta-infer/{controls,lib} \
                    sgl-workspace/sgl-nvidia-mega \
                    sgl-workspace/sglang/sgl-kernel sgl-workspace/sglang/3rdparty \
                    hy4-align; do
            if [[ -e "$path" ]]; then sources+=("$path"); fi
        done
        tar --exclude=.git --exclude=__pycache__ --exclude=.ssh --exclude=.env \
            --exclude='*/tornado/test/test.key' --exclude='*.safetensors' -cf - "${sources[@]}"
    ) | tar -C "$dst" -xf -
    if [[ "$model" == dsv41-flash ]]; then mkdir -p "$dst/opt/dsv41/cache"; fi
    # Only the NVFP4 Flash series installs a license outside the runtime tree.
    if [[ "$model" == glm53-flash-nvfp4 ]]; then
        mkdir -p "$dst/usr/share/licenses" /usr/share/licenses
        cp -a "$src/usr/share/licenses/metainfer-glm53-flash-tp4-c" "$dst/usr/share/licenses/"
        cp -a "$dst/usr/share/licenses/metainfer-glm53-flash-tp4-c" /usr/share/licenses/
    fi
    /usr/bin/python3 /build/tools/prepare.py "/build/models/$package/optimizations/$model.json" --root "$dst" --verify
done
# Deduplicate byte-identical libraries, never different CUDA or Python builds.
if command -v hardlink >/dev/null; then hardlink -t -s 1MiB /runtimes; fi
