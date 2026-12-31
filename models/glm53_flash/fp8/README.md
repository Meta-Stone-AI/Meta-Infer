# Build GLM-5.3 Flash FP8 from source

[English](README.md) · [简体中文](README.zh-CN.md)

Start from SGLang v1.0.0 at commit `168f85b3a1d85935da845cef2dd7fdd777329db1`. The patches in this directory capture changes the Meta-Infer team made to SGLang. See the Apache-2.0 license and NOTICE at the repository root.

| File | Change |
| --- | --- |
| `tilelang_kernel.py` | Adjust DSA tile sizes and thread counts. |
| `kda.py` | Read strided convolution output directly during Q and K normalization to avoid contiguous copies. |
| `mhc.py` | Keep split-K output indices explicit so TileLang can check that parallel writes use distinct rows. |
| `fused_moe_triton_kernels.py` | Represent intermediate expert activations in FP8 with group scales. |
| `cp_decode_attn_tp.py` | Register the GLM Flash context-parallel layout. |
| `glm5_next.py` | Scope the decode attention parallel context to the layers that use it. |

The [installer](../../../tools/flash_fp8.py) validates the six patches together with [12 release targets](../optimizations/glm53-flash-fp8.json). For the two complete file replacements, it checks the upstream hashes in [original.json](original.json). Each newly added file must have an unused path. Unrecognized inputs stop the build.

To replay the changes offline, run the following command from the repository root with the path to an unmodified upstream package.

```bash
METAINFER_FLASH_FP8_SOURCE_DIR=/checkout/python/sglang python3 -B -m unittest discover -s tests -p test_flash_fp8.py
```
