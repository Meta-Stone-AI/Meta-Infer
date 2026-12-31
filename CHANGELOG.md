# Changelog

[English](CHANGELOG.md) · [简体中文](CHANGELOG.zh-CN.md)

## 1.0.0 — Initial release

Meta-Infer v1.0.0 packages eight deployment profiles for PCIe-connected NVIDIA SM120 GPUs under the [Apache License 2.0](LICENSE).

### Highlights

- **Long-context inference.** In [agent replay benchmarks](README.md#benchmarks) at matched root-session concurrency, the four models delivered 1.66–2.79× the output throughput of SGLang v1.0.1. The benchmark tables list per-model latency and SLO results.
- **Unified image** `metainfer:all` includes eight deployment profiles (`glm53`, `glm54-nvfp4`, `step5`, `hy4`, `hy41-flash`, `glm53-flash-fp8`, `glm53-flash-nvfp4`, and `dsv41-flash`) with `--mode auto` detection and native SGLang v1.0.0 fallback.
- **[GLM-5.4 NVFP4](docs/deployment/serving.md#glm54)** uses a separate runtime for three-stage prefill across two eight-GPU hosts and decode on a third eight-GPU host. It stores KV in NVFP4 and enables host caching on the prefill nodes.
- **HY4.1 Flash NVFP4** uses the `RadixArk/Hy4.1-flash-NVFP4` checkpoint with BF16 Engram, FP8 KV cache and DFly 2.1 speculative decoding. Prefill and decode each use four SM120 GPUs on one host.
- **Kernels and patches.** The source tree includes 559 patch files and 45 CUDA/C++ source and header files. Six operator families cover attention and indexing, MoE dispatch, PCIe collectives, KV caching, activation and projection fusion, and speculative decoding with graph execution.
- **PCIe Low-Bit Quantized Collectives**: Custom FP8/NVFP4/INT8 collective primitives (`int8_all_reduce.cu`, `nvfp4_collectives.cu`, `quantized_collectives`, `dsv41_cp_fp8_collectives`) with local FP32 accumulation.
- **KV cache and model quality.** Compact KV layouts store NoPE at low precision and retain RoPE in BF16. The [GLM-5.3 evaluation](README.md#benchmarks) compares the original model with a communication-aware QAD checkpoint across 12 benchmarks. The source package does not include model weights.
- **Reproducible Verification & CPU Launch Previews**: Offline `--dry-run` launch planning, `make test`, `make replay`, `make verify`, and `make smoke` verification suite.
