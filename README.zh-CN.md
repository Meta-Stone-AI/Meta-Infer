<div align="center">

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wordmark-dark.png">
    <img src="docs/assets/wordmark.png" width="210" alt="MetaStone">
  </picture>
</p>

<h1>Meta-Infer</h1>

<p><strong>面向 PCIe 互联 GPU 的长上下文大模型推理引擎</strong></p>

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/Lang-English-2563EB?style=flat-square" alt="English"></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/语言-简体中文-0D9488?style=flat-square" alt="简体中文"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-1E293B?style=flat-square" alt="Apache 2.0"></a>
  <a href="docs/README.zh-CN.md"><img src="https://img.shields.io/badge/文档-指南与参考-475569?style=flat-square" alt="文档"></a>
</p>

<p>
  <a href="#核心亮点">核心亮点</a> ·
  <a href="#实测表现">实测表现</a> ·
  <a href="#支持的模型与配方">支持模型</a> ·
  <a href="#核心算子与优化体系">核心算子</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/README.zh-CN.md">完整文档</a>
</p>

</div>

[English](README.md) · [简体中文](README.zh-CN.md)

---

**Meta-Infer** 是面向 PCIe 互联 GPU 的长上下文推理引擎。针对 PCIe 互联带宽和显存容量的限制，Meta-Infer 通过定制算子、低比特跨卡通信和 KV 缓存压缩，降低长输入预填充和逐词解码的延迟与显存开销。

Meta-Infer 针对 **NVIDIA SM120** GPU 优化，支持单机推理和多机预填充与解码分离部署。仓库包含 **550+ 个补丁文件**和 **45 个 CUDA/C++ 源文件及头文件**，覆盖六类定制与融合算子。

<h2 id="核心亮点">核心亮点</h2>

- **长上下文 Agent 回放**。在相同根会话并发下，四个模型的输出吞吐达到 SGLang v1.0.1 的 **1.66–2.79×**，TPOT P99 降低 **23.2%–89.6%**。满足全部 6 项 SLO 门限时，GLM-5.3 和 DeepSeek-V4.1-Flash 的最大有效吞吐分别达到 **530.6 tok/s** 和 **990.3 tok/s**。
- **低比特计算与 PCIe 量化通信**。SM120 部署配方按模型选用 NVFP4 计算和 FP8、NVFP4 或 INT8 集合通信。部分算子采用 FP32 累加，降低低精度累加的溢出风险。在三组同机对照测试中，开启通信量化后吞吐提升 **19.9%–42.0%**。
- **GLM-5.3 通信量化感知蒸馏（QAD）**。QAD 同时考虑 NVFP4 权重与激活缩放以及跨卡通信量化误差。在 12 项评测（24,298 题）中，QAD 有 **10 项**得分高于官方原版，均分从 **66.81 提升至 67.86（+1.04）**。
- **单一镜像，8 套部署配方。** 使用 `--mode auto` 自动识别权重，通过 `--dry-run` 在 CPU 上预览启动计划。未匹配到配方时，启动器自动回退到原生 SGLang。

<h2 id="实测表现">实测表现</h2>

<details markdown="1">
<summary><strong>1. 真实 Agent 场景回放对比 SGLang v1.0.1</strong></summary>

以下数据均在配置相同的 SM120 GPU 集群（PCIe 互联）上采用真实编程 Agent 轨迹回放与统一 6 项 SLO 门限（TTFT P50/P75/P90/P99 &lt; 4/8/12/30 s，TPOT P50/P99 &lt; 18.18/40 ms）测得。星号（&#42;）表示该吞吐倍数以未通过全部 SLO 门限的对照结果为参考。

| 模型 | 评测维度 | SGLang v1.0.1（对齐并行·最小改动） | Meta-Infer | 实测提升 |
| --- | --- | --- | --- | --- |
| **GLM-5.3** | SLO 最大有效吞吐 | 73.2 tok/s | **530.6 tok/s** | **7.25× 有效吞吐** |
| **GLM-5.3** | 同根并发对照 | 145.3 tok/s · TTFT P99 42.58 s · TPOT P99 35.38 ms | **404.7 tok/s · TTFT P99 6.18 s · TPOT P99 27.16 ms** | **2.79× 吞吐 · TTFT P99 -85.5% · TPOT P99 -23.2%** |
| **Step-5** | SLO 最大有效吞吐 | 全档未达标（参考 44.7 tok/s · TPOT P99 78.6 ms） | **430.5 tok/s · TPOT P99 15.5 ms** | **9.63×\* 吞吐 · 达标** |
| **Step-5** | 同根并发对照 | 44.7 tok/s · TTFT P99 24.09 s · TPOT P99 78.6 ms | **92.5 tok/s · TTFT P99 4.57 s · TPOT P99 8.2 ms** | **2.07× 吞吐 · TTFT P99 -81.0% · TPOT P99 -89.6%** |
| **GLM-5.3-Flash** | SLO 最大有效吞吐 | 未达标（参考 188.1 tok/s · TPOT P99 83.8 ms） | **952.0 tok/s · TPOT P99 32.8 ms** | **5.06×\* 吞吐 · TPOT P99 -60.9%** |
| **GLM-5.3-Flash** | 同根并发对照 | 188.1 tok/s · TTFT P99 13.30 s · TPOT P99 83.8 ms | **327.2 tok/s · TTFT P99 2.04 s · TPOT P99 12.5 ms** | **1.74× 吞吐 · TTFT P99 -84.7% · TPOT P99 -85.1%** |
| **DeepSeek-V4.1-Flash** | SLO 最大有效吞吐 | 389.6 tok/s | **990.3 tok/s** | **2.54× 有效吞吐** |
| **DeepSeek-V4.1-Flash** | 同根并发对照 | 560.9 tok/s · TTFT P99 5.28 s · TPOT P99 100.5 ms | **932.8 tok/s · TTFT P99 6.01 s · TPOT P99 38.8 ms** | **1.66× 吞吐 · TTFT P99 +13.8% · TPOT P99 -61.4%** |

</details>

<details markdown="1">
<summary><strong>2. PCIe 通信量化同机开关消融（叠加在 Meta-Infer 系统优化之上）</strong></summary>

| 模型 | 关闭通信量化（原始通信 + 系统优化） | 开启通信量化（通信量化 + 系统优化） | 通信量化净收益 |
| --- | --- | --- | --- |
| **GLM-5.3-Flash** | 原始通信基线（1.00×） | 吞吐 **1.42×**，并发承载力 +33% | **输出吞吐 +41.96%** · TPOT P99 -5.5% |
| **GLM-5.3** | 原始通信基线（1.00×） | 吞吐 **1.30×** | **吞吐 +29.5%** · 请求延迟 -22.8% |
| **Step-5** | TTFT P50 5.31 s（超过 4 s 门限） | **TTFT P50 3.91 s**（TTFT P50 达标） | **吞吐 +19.88%** · TTFT P50 -26.3% / P95 -31.8% |

</details>

<details markdown="1">
<summary><strong>3. GLM-5.3 通信量化感知蒸馏（QAD）精度对比</strong></summary>

在全链路低比特计算与通信量化路径下，覆盖代码编程、软件工程、超长上下文召回、通用/科学推理、严格指令遵循与 Agent 自动化共 **12 项评测、24,298 题**：

| 评测集 | 题数 | GLM-5.3 官方原版 | Meta-Infer QAD (NVFP4) | 相对原版 Δ |
| --- | :---: | :---: | :---: | :---: |
| **GPQA-Diamond** | 198 | 94.44 | **92.42** | -2.02 |
| **LiveCodeBench** | 1,055 | 90.14 | **91.00** | **+0.86** |
| **MMLU-Pro** | 12,032 | 87.94 | **87.95** | **+0.01** |
| **MRCR 8-needle** | 800 | 83.01 | **83.69** | **+0.68** |
| **SWE-bench Multilingual** | 300 | 83.33 | **84.33** | **+1.00** |
| **AdvancedIF** | 1,645 | 78.36 | **77.69** | -0.67 |
| **IFBench** | 300 | 57.44 | **58.11** | **+0.67** |
| **AutomationBench** | 600 | 50.00 | **52.50** | **+2.50** |
| **OfficeQA Pro** | 90 | 53.70 | **54.81** | **+1.11** |
| **HealthBench** | 5,000 | 59.57 | **60.07** | **+0.50** |
| **HLE（纯文本）** | 2,158 | 39.94 | **40.92** | **+0.98** |
| **ARC-AGI-2** | 120 | 23.89 | **30.79** | **+6.90** |
| **12 项评测集均分** | **24,298** | **66.81** | **67.86** | **+1.04** |

QAD 在 **10/12** 项评测中得分更高。平均分差按 12 项各自的分差求均值后四舍五入。

</details>

<h2 id="支持的模型与配方">支持的模型与部署配方</h2>

共享基座固定使用 SGLang v1.0.0，GLM-5.4 在同一镜像内使用[独立运行时](docs/getting-started/dependencies.zh-CN.md)。第一张表的 Agent 回放测试使用 SGLang v1.0.1 作为对照。各角色或副本分别使用 `metainfer:all` 镜像启动独立容器。多机 PD 拓扑可通过 `--role router` 启动统一路由入口。

| 模型 | `--model` | 部署拓扑 | 核心系统与算子优化 |
| --- | --- | --- | --- |
| **GLM-5.3 NVFP4** | `glm53` | 3 台 × 8 卡（2P1D + Router） | 非均匀 PP（`18/21/21/18`）、464B FP4 KV、`fused_sm120` 融合索引、16 行 b12x/CUTLASS 动态派发、DCP4 验证分摊 |
| **[GLM-5.4 NVFP4](docs/deployment/serving.zh-CN.md#glm54)** | `glm54-nvfp4` | 3 台 × 8 卡（2P1D + Router） | 单请求 1M 上下文、三段预填充（4/8/4 卡）、NVFP4 KV 缓存、预填充端 HiCache、TP8 与 DCP4 解码 |
| **Step-5 NVFP4** | `step5` | 2 台 × 8 卡（1P1D + Router） | 异构并行 KV 传输（`TP4×PP2 → TP8`）、SM120 定制 CUDA 核（`warp_moe.cu`、`direct_fp8.cu`）、零权重后缀投机 |
| **HY4 NVFP4** | `hy4` | 3 台 × 8 卡（2P1D + Router） | 432B NVFP4 KV、`dfly` 流内校验 + 30 档 CUDA Graph、队首 KV 预分配回填、`silu_fp8` 融合 |
| **[HY4.1 Flash NVFP4](docs/deployment/serving.zh-CN.md#hy41-flash)** | `hy41-flash` | 1 台 × 8 卡（1P1D + Router） | 预填充 TP2/PP2/CP2/EP2，解码 TP4，DFly 2.1（1 个锚点 + 4 个草稿 token），BF16 Engram，FP8 KV 缓存 |
| **[GLM-5.3-Flash FP8](docs/reference/glm53-flash.zh-CN.md)** | `glm53-flash-fp8` | 单机 8 卡 | 交错 CP8、16K 分块、`sm12x_moe_op` W4A4 小批专家、`kda_owner_kernels`、HiCache 分层前缀缓存 |
| **[GLM-5.3-Flash NVFP4](docs/reference/glm53-flash.zh-CN.md)** | `glm53-flash-nvfp4` | 单机双 4 卡独立副本 | 320B FP4 KV（`flash_fp4_reader` / `tilelang_kernel`）、`nvfp4_collectives.cu`、`kda_replayssm_spec_decode` |
| **[DeepSeek-V4.1-Flash](docs/reference/deepseek-v41-flash.zh-CN.md)** | `dsv41-flash` | 单机 8 卡 | NUMA 亲和绑定、TP8/EP4、`dsv41_context_parallel` 专家输入先压再传、`dsv41_cp_fp8_collectives` 分组 FP8 归约 |

<h2 id="核心算子与优化体系">核心算子与优化体系</h2>

八套部署配方共用 **559 个补丁文件**和 **45 个 CUDA/C++ 文件**（16 个 `.cu` 源文件、29 个 `.cuh` 头文件）。每套配方按需选用补丁。下表按六类算子列出对应的实现与实测结果。 各项数据来自不同负载和基线下的单独测试，不能相加推算端到端性能。

| 算子大类 | 仓库核心模块 | 实测收益 |
| --- | --- | --- |
| **SM120 注意力与索引** | `fused_sm120`（`sm120_dsa_indexer.cuh`）、`sparse_mla_sm120`、`flash_fp4_reader`、`tilelang_kernel`；Step-5 `direct_fp8.cu` / `index_fp8.cu` / `tile.cu` / `scoring_sm120` | 多请求融合索引使 512K H95 下的 TTFT P50 缩短 **1.694 s**。使用 99 KB 共享内存的稀疏 MLA 加速比为 **1.32×**。TileLang DSA 在 128K 下吞吐提升 **4.4%**。 |
| **MoE 与小批量动态派发** | `glm53_b12x_decode`、`glm53_b12x_prefill`、`sm12x_moe_op`、`b12x_shared_mxfp4_op`、`weight_tma_hook`；Step-5 `warp_moe.cu` / `route.cu` / `balance.cu` | 16 行及以下使用 b12x，超过 16 行使用 CUTLASS，分块补零量减少 87%，小批量性能提升 **7.61%**。 |
| **PCIe 低比特量化通信** | `int8_all_reduce.cu`、`quantized_collectives`、`nvfp4_collectives.cu`（`owner.cu` / `vocab.cu`）、`dsv41_context_parallel`、`dsv41_cp_fp8_collectives`、`quantized_rs`、`packed_route_ag` | 量化传输与本地 FP32 累加使 GLM-5.3 预填充吞吐提升 **27.4%–29.5%**。CP 读地址折叠使寻址耗时降低 **70.6%**。 |
| **非对称紧凑 KV 缓存** | `glm_fp4_cache`（464B）、`hy4_nvfp4_kv`（432B）、`glm_flash_fp4`（320B）、`glm_fp4_staging.cuh`、`fp4_kv` / `fp8_kv` | 量化 NoPE，RoPE 保留 BF16。在测试配置下，每个 token 的 KV 存储开销降低 **至少 43%**，KV 池容量达到基线的 **7.8–18.8 倍**。 |
| **激活与投影纵向融合** | `silu_fp8`、`fused_owner_epilogue`、`lowm_tma`、`kda_owner_kernels`、GDN `BV=16`、Attention Sink 9→1 融合 | 算子融合减少中间数据读写。KDA 投影加速比为 **1.8–2.0×**，GDN 耗时降低 **17.6%**。 |
| **投机解码与图执行编排** | `dfly`、`dcp_verify_indexer_rows`、`kda_replayssm_spec_decode`、`hot_whole_suffix`、`request_suffix_draft`、`sharded_mtp_top1`、30 档 CUDA Graph + Overlap | 后缀投机解码使 Step-5 在 512K 下吞吐提升 **59.5%–62.7%**。HY4 八路解码吞吐提升 **16.2%**，Agent TTFT P90 降低 **51.7%**。 |

<h2 id="快速开始">快速开始</h2>

### 1. 本地预览启动计划（纯 CPU，无需 GPU）

```bash
python3 -m metainfer --model hy4 --role decode --host 192.0.2.12 \
  --interface eth0 --ib mlx5_0 --dry-run

python3 -m metainfer --model step5 --role router \
  --prefill-host 192.0.2.10 --decode-host 192.0.2.12 --dry-run
```

### 2. 构建统一镜像

在 Linux amd64 上准备 Docker Buildx、Python 3.10+、Make、Bash、`tar`、`curl` 和 `sha256sum`（构建阶段无需 GPU 或模型权重）：

```bash
make image
docker run --rm metainfer:all --list-models
```

默认构建使用 `metainfer:all`。使用[版本镜像归档](docs/developer-guide/release.zh-CN.md)时，将 `IMAGE` 设为 `docker load` 输出的完整标签，保留上个版本以便回滚。

确认输出中 `native: true` 且 8 套配方均为 `packaged: true`。精简构建或离线构建请参考[构建指南](docs/getting-started/build.zh-CN.md)。

### 3. 启动模型服务

```bash
export WEIGHTS=/absolute/path/to/checkpoint
docker run --rm --init --gpus 1 --shm-size 4g \
  -p 127.0.0.1:30000:30000 -v "$WEIGHTS:/model:ro" "${IMAGE:-metainfer:all}" \
  --mode native --model-path /model --host 0.0.0.0 --port 30000 -- --tp-size 1
```

发起健康检查与对话请求：

```bash
curl -fsS http://127.0.0.1:30000/health &&
curl -fsS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"/model","messages":[{"role":"user","content":"What is 2 + 3?"}],"max_tokens":64}'
```

多机 1P1D / 2P1D 部署与 `--trust-remote-code` 说明详见[部署指南](docs/deployment/serving.zh-CN.md)与 [Step-5 双节点部署](docs/deployment/step5.zh-CN.md)。

## 验证与文档

- `make test` — 离线 CPU 测试，校验模型识别、启动计划与路由契约。
- `make replay` — 基于[固定上游源码](docs/getting-started/dependencies.zh-CN.md)验证完整补丁链。
- `make verify` — 在隔离容器中逐一校验 8 套部署配方的激活与文件完整性。
- `make smoke` — GPU 环境下的引擎导入、算子与 Router 冒烟测试。

更多文档：[快速上手](docs/getting-started/quickstart.zh-CN.md) · [常见问题排查](docs/getting-started/troubleshooting.zh-CN.md) · [文档导航](docs/README.zh-CN.md) · [优化原理详解](docs/reference/optimizations.zh-CN.md) · [KV 缓存布局](docs/reference/kv-cache-layout.zh-CN.md) · [基准测试](benchmarks/README.zh-CN.md) · [参与贡献](CONTRIBUTING.zh-CN.md)

## 引用

如果 Meta-Infer 对你的研究或生产部署有所帮助，欢迎引用：

```bibtex
@software{metainfer2026,
  title  = {Meta-Infer: Long-Context LLM Inference on PCIe-Connected GPUs},
  author = {MetaStone},
  year   = {2026},
  url    = {https://github.com/Meta-Stone-AI/Meta-Infer}
}
```

## 许可与致谢

本项目基于 [Apache 2.0 协议](LICENSE)开源。第三方声明与归属见 [NOTICE](NOTICE)、[THIRD_PARTY_NOTICES.zh-CN.md](THIRD_PARTY_NOTICES.zh-CN.md) 与 [BSD-3-Clause](patches/common/LICENSE-BSD-3-Clause)。感谢 [SGLang](https://github.com/sgl-project/sglang) 与 [FlashInfer](https://github.com/flashinfer-ai/flashinfer) 开源社区。
