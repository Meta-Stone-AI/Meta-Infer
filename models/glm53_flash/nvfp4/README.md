# Build GLM-5.3 Flash NVFP4

[English](README.md) · [简体中文](README.zh-CN.md)

The [installer](../../../tools/flash_nvfp4.py) verifies a temporary copy of the [FP8 build](../fp8/README.md) and applies two sets of changes. The [packager](../../../tools/bundle_flash.py) compares the result against the pristine SGLang base. The NVFP4 profile includes all required FP8 changes and activates directly at startup.

1. The [prerequisite manifest](manifest.json) adds four Python modules and applies nine patches. These cover short-suffix scheduling, TMA for small row counts, KDA output fusion, persistent weights, ReplaySSM and safeguards for the greedy output head. The installer normalizes line endings after verifying the FP8 inputs.
2. The [TP4 manifest](../optimizations/glm53-flash-nvfp4.json) covers 31 targets. Both stages modify `reduced_greedy_head.py`, `ops.py`, and `logits_processor.py`, giving 41 distinct paths. The installer verifies intermediate hashes, final hashes and Python syntax before installation and retains the TP4 BSD license.

The [TP4 profile](../profiles/glm53-flash-nvfp4.json) uses four SM120 GPUs, 48 active requests, and a request-scoped KDA replay ring. The [CUDA build](../optimizations/src/glm53_flash_nvfp4/nvfp4_collectives/build.sh) compiles the PCIe collectives, embedding exchange, and vocabulary exchange. Eligible two-stage reductions return FP8 results. Greedy draft graphs exchange Top-1 candidates.

Replay the entire patch chain against a clean SGLang v1.0.0 checkout at commit `168f85b3a1d85935da845cef2dd7fdd777329db1`. Run this command from the Meta-Infer repository root.

```bash
METAINFER_FLASH_NVFP4_SOURCE_DIR=/path/to/sglang/python/sglang \
  python3.12 -B -m unittest discover -s tests -p test_flash_nvfp4.py -v
```

Offline replay verifies source composition. Kernel dispatch depends on hardware, input shapes and deployment settings. Follow the [validation guide](../../../docs/developer-guide/validation.md) to check the active code paths.
