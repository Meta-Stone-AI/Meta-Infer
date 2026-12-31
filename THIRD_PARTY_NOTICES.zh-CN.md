# 第三方声明

[English](THIRD_PARTY_NOTICES.md) · [简体中文](THIRD_PARTY_NOTICES.zh-CN.md)

本文列出 Meta-Infer 源码发行包和公开构建的主要依赖。源码随附 [Apache 许可证 2.0](LICENSE)、[项目声明](NOTICE)、源文件头和各组件的许可证。再分发时请保留适用的署名声明并标记修改过的文件。

## 源码与补丁

| 组件 | 仓库中的内容 | 许可证与署名 |
| --- | --- | --- |
| [SGLang](https://github.com/sgl-project/sglang) | [共享模型补丁](patches/common/manifest.json)、[算子映射](patches/operators.json)、[模型专用源码](models)和 [DeepSeek 补丁](models/deepseek/patches) | [Apache-2.0](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/LICENSE)。HY4 文件包含 HunYuan、SGLang 和 vLLM 声明。 |
| [SGLang Prometheus 指标导出](https://github.com/sgl-project/sglang/pull/56463) | [渲染器](patches/common/sglang/srt/observability/prometheus_exposition.py)、HTTP 集成和[测试](tests/metrics) | Apache-2.0。基于 luccafong 的提交 0025372e653f 和 002abd9061ad，适配固定版本的 SGLang 目录、停机同步和通用错误响应。 |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | [SM120 索引器](kernels/attention/fused_sm120)、[FlashInfer 补丁](patches/common/flashinfer)和 [TP4 适配](models/glm53_flash/optimizations/src/glm53_flash_nvfp4/tp4_c) | [上游许可证及例外](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/LICENSE)。另见 [SM120 暂存代码](patches/common/LICENSE-BSD-3-Clause)及其 [TP4 副本](models/glm53_flash/optimizations/src/glm53_flash_nvfp4/tp4_c/LICENSE-BSD-3-Clause)的 BSD-3-Clause 条款。 |
| [vLLM](https://github.com/vllm-project/vllm) | [All-reduce 同步](kernels/communication/int8_all_reduce.cu)、分布式状态、量化、模型和 MoE 适配 | [Apache-2.0](https://github.com/vllm-project/vllm/blob/v0.6.4.post1/LICENSE)。[分布式状态补丁](models/glm53/optimizations/public-glm53/sglang/srt/distributed/parallel_state.py.patch)还保留了从 [vLLM](https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/distributed/parallel_state.py) 继承的 NVIDIA Megatron-LM 署名。[NOTICE](NOTICE) 收录了适用的 NVIDIA BSD 声明。 |
| [Step5 预览版](https://github.com/sgl-project/sglang/tree/dfcafb2d952b6472d62626b13f94bc7c4b482841/python/sglang) | [角色专用改动](models/step5/source)、[补丁输入](models/step5/source/patches.json)和[目标摘要](models/step5/files.json) | [SGLang 许可证](https://github.com/sgl-project/sglang/blob/dfcafb2d952b6472d62626b13f94bc7c4b482841/LICENSE)。组装文件包含 StepFun、SGLang 和 vLLM 的贡献。CuTe 的其他声明见下文。 |

## 构建输入

- [基础构建](docker/Dockerfile.base)使用[固定的 SGLang 镜像](base.lock)。[Flash 构建](docker/Dockerfile.full)基于同一份 [v1.0.0 源码](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/LICENSE)生成 [FP8、NVFP4 差异文件](models/glm53_flash)。版本见[依赖清单](docs/getting-started/dependencies.zh-CN.md)。
- GLM-5.4 运行时从[单独锁定的 SGLang 镜像](models/glm54/base.lock)获取 Python 源码、含 FlashInfer 0.7.8 在内的依赖包和 Router。分发 `--flash` 或 `--all` 构建时，请同时核对这份源镜像与共享基座中的声明。
- HY4 算子基于 [Tencent hpc-ops](https://github.com/Tencent/hpc-ops/tree/cb43820383756d1c207402eb5f2a9706cfe25e47) 构建。其[许可证](https://github.com/Tencent/hpc-ops/blob/cb43820383756d1c207402eb5f2a9706cfe25e47/LICENSE.txt)包含 MIT 条款和 NVIDIA CUTLASS BSD-3-Clause 声明。构建时将该文件复制到库旁并命名为 `hpc-ops-LICENSE.txt`。
- Step5 构建选用预览版中的部分文件。部分 [SM90 辅助代码](https://github.com/sgl-project/sglang/blob/dfcafb2d952b6472d62626b13f94bc7c4b482841/python/sglang/kernels/ops/attention/step5/cute/sm90/kernel_utils/cute_utils.py)采用 **Apache-2.0 AND BSD-3-Clause**。文件头注明 [FlashAttention](https://github.com/Dao-AILab/flash-attention/tree/0256114fe2381ab293503219bdd9078de3cd26b3) 和 [Quack](https://github.com/Dao-AILab/quack/blob/2d98b796a3e04e31c433b5fc40daf14954c4da09/LICENSE) 贡献。详见 [FlashAttention 条款](models/step5/source/licenses/FlashAttention-BSD-3-Clause.txt)及 [NVIDIA CUTLASS 条款](models/step5/source/licenses/CUTLASS.txt)。NVIDIA 另行提供 [CuTe DSL 软件条款](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/license.html)。

## 镜像与外部资源

公开 Dockerfile 从基础镜像复制系统软件、Python 包、原生库和 CUDA 组件。分发前请检查各镜像中的包版本、许可证和声明，核对对应版本的 [NVIDIA CUDA 协议](https://docs.nvidia.com/cuda/eula/index.html)及基础镜像条款。公开构建的项目及组件声明位于 `/app/LICENSE`、`/app/NOTICE`、`/app/LICENSE-BSD-3-Clause` 和 `/app/models/step5/source/licenses/`。

用户需按各自适用的条款自行提供权重、分词器和相关模型代码。[可选网关示例](examples/llmd.py)引用的 llm-d 和 Envoy 镜像需单独获取。
