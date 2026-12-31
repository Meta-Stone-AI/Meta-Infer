#!/usr/bin/env bash
# Run inside the NVFP4 build stage, after the component installer has verified its sources.
set -euo pipefail
cd "$(dirname "$0")"
for lib in nvfp4_collectives owner vocab; do
    nvcc -O3 --use_fast_math -std=c++17 -gencode arch=compute_120a,code=sm_120a \
        -Xcompiler=-fPIC -shared "$lib.cu" -o "../$lib.so"
done
python3 -B - <<'PY'
import ctypes
for lib, funcs in {"nvfp4_collectives": ["metainfer_nvfp4_all_reduce", "metainfer_nvfp4_exchange"], "vocab": ["metainfer_nvfp4_exchange"], "owner": ["metainfer_nvfp4_exchange"]}.items():
    dll = ctypes.CDLL("../" + lib + ".so")
    for func in funcs:
        getattr(dll, func)
    if lib == "nvfp4_collectives" and dll.metainfer_nvfp4_return_mode() != 2:
        raise RuntimeError("Expected FP8 return without local BF16 bypass")
PY
sha256sum ../{nvfp4_collectives,owner,vocab}.so > libraries.sha256
