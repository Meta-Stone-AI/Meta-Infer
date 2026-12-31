# Third-party notices

[English](THIRD_PARTY_NOTICES.md) · [简体中文](THIRD_PARTY_NOTICES.zh-CN.md)

This inventory covers the Meta-Infer source distribution and the main inputs to the public build. The [Apache License 2.0](LICENSE), [project notice](NOTICE), source headers and component license files accompany the source. Keep applicable attribution notices and mark modified files when preparing another distribution.

## Source and patches

| Component | Material in this tree | License and attribution |
| --- | --- | --- |
| [SGLang](https://github.com/sgl-project/sglang) | [Shared model patches](patches/common/manifest.json), [kernel mapping](patches/operators.json), [model-specific sources](models) and [DeepSeek patches](models/deepseek/patches) | [Apache-2.0](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/LICENSE). HY4 files include HunYuan, SGLang and vLLM notices. |
| [SGLang Prometheus exposition](https://github.com/sgl-project/sglang/pull/56463) | [Renderer](patches/common/sglang/srt/observability/prometheus_exposition.py), HTTP integration and [tests](tests/metrics) | Apache-2.0. Adapted from luccafong’s work (0025372e653f and 002abd9061ad) for the pinned SGLang layout, shutdown synchronization and generic error responses. |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | [SM120 indexer](kernels/attention/fused_sm120), [FlashInfer patches](patches/common/flashinfer) and [TP4 adaptations](models/glm53_flash/optimizations/src/glm53_flash_nvfp4/tp4_c) | [Upstream license and exceptions](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/LICENSE). See the BSD-3-Clause text for [SM120 staging](patches/common/LICENSE-BSD-3-Clause) and its [TP4 copy](models/glm53_flash/optimizations/src/glm53_flash_nvfp4/tp4_c/LICENSE-BSD-3-Clause). |
| [vLLM](https://github.com/vllm-project/vllm) | [All-reduce synchronization](kernels/communication/int8_all_reduce.cu), distributed state, quantization, model and MoE adaptations | [Apache-2.0](https://github.com/vllm-project/vllm/blob/v0.6.4.post1/LICENSE). The [distributed-state patch](models/glm53/optimizations/public-glm53/sglang/srt/distributed/parallel_state.py.patch) also preserves the NVIDIA Megatron-LM attribution inherited through [vLLM](https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/distributed/parallel_state.py). The applicable NVIDIA BSD notice is reproduced in [NOTICE](NOTICE). |
| [Step5 preview](https://github.com/sgl-project/sglang/tree/dfcafb2d952b6472d62626b13f94bc7c4b482841/python/sglang) | [Role-specific changes](models/step5/source), [patch inputs](models/step5/source/patches.json) and [target digests](models/step5/files.json) | [SGLang license](https://github.com/sgl-project/sglang/blob/dfcafb2d952b6472d62626b13f94bc7c4b482841/LICENSE). The assembled files include contributions from StepFun, SGLang and vLLM. The CuTe code includes the additional notices below. |

## Build inputs

- The [base build](docker/Dockerfile.base) uses the [pinned SGLang image](base.lock). The [Flash build](docker/Dockerfile.full) uses the same [v1.0.0 source tree](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/LICENSE) with [FP8 and NVFP4 changes](models/glm53_flash). The [build inputs](docs/getting-started/dependencies.md) list the versions.
- The GLM-5.4 runtime uses a [separately pinned SGLang image](models/glm54/base.lock) for its Python sources, packages including FlashInfer 0.7.8, and router. Review notices in that source image as well as the shared base when distributing the `--flash` or `--all` build.
- The HY4 operator is built from [Tencent hpc-ops](https://github.com/Tencent/hpc-ops/tree/cb43820383756d1c207402eb5f2a9706cfe25e47). Its [license](https://github.com/Tencent/hpc-ops/blob/cb43820383756d1c207402eb5f2a9706cfe25e47/LICENSE.txt) contains the MIT terms and an NVIDIA CUTLASS BSD-3-Clause notice. The build copies that file next to the library as `hpc-ops-LICENSE.txt`.
- The Step5 build uses selected files from the preview. Some [SM90 helpers](https://github.com/sgl-project/sglang/blob/dfcafb2d952b6472d62626b13f94bc7c4b482841/python/sglang/kernels/ops/attention/step5/cute/sm90/kernel_utils/cute_utils.py) carry **Apache-2.0 AND BSD-3-Clause**. The headers credit [FlashAttention](https://github.com/Dao-AILab/flash-attention/tree/0256114fe2381ab293503219bdd9078de3cd26b3) and [Quack](https://github.com/Dao-AILab/quack/blob/2d98b796a3e04e31c433b5fc40daf14954c4da09/LICENSE). See the [FlashAttention terms](models/step5/source/licenses/FlashAttention-BSD-3-Clause.txt) and [NVIDIA CUTLASS terms](models/step5/source/licenses/CUTLASS.txt). NVIDIA publishes [separate terms for the CuTe DSL software](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/license.html).

## Images and external assets

The public Dockerfiles copy components from base images, including system software, Python packages, native libraries and CUDA components. Review the package versions, corresponding licenses and notices in each image before distributing it. Check the [NVIDIA CUDA agreement](https://docs.nvidia.com/cuda/eula/index.html) for the packaged version and the applicable base-image terms. In the public build, `/app/LICENSE`, `/app/NOTICE`, `/app/LICENSE-BSD-3-Clause` and `/app/models/step5/source/licenses/` hold project and component notices.

Users supply checkpoints, tokenizers and any associated model code independently under their own terms. The [optional gateway example](examples/llmd.py) references llm-d and Envoy container images that are obtained separately.
