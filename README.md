<div align="center">

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wordmark-dark.png">
    <img src="docs/assets/wordmark.png" width="210" alt="MetaStone">
  </picture>
</p>

<h1>Meta-Infer</h1>

<p><strong>Long-context LLM inference on PCIe-connected GPUs</strong></p>

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/Lang-English-2563EB?style=flat-square" alt="English"></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/Lang-简体中文-0D9488?style=flat-square" alt="简体中文"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-1E293B?style=flat-square" alt="Apache 2.0"></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/Docs-Guides%20%26%20Reference-475569?style=flat-square" alt="Docs"></a>
</p>

<p>
  <a href="#highlights">Highlights</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#supported-models">Supported Models</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/README.md">Documentation</a>
</p>

</div>

[English](README.md) · [简体中文](README.zh-CN.md)

---

**Meta-Infer** is an inference engine for long-context workloads on PCIe-connected GPUs. It combines optimized GPU kernels, low-bit communication and KV cache compression to reduce latency and memory use during prefill and decoding.

Meta-Infer targets **NVIDIA SM120** GPUs and supports both single-host inference and separate prefill and decode hosts. The source tree includes **550+ patch files** and **45 CUDA/C++ source and header files**. The kernels cover six families of custom and fused operators.

<h2 id="highlights">Highlights</h2>

- **Long-context agent replay**. At matched root-session concurrency, Meta-Infer delivers **1.66–2.79×** the output throughput of SGLang v1.0.1 and reduces TPOT P99 by **23.2%–89.6%** across four models. Under all six SLO gates, GLM-5.3 reaches **530.6 tok/s** and DeepSeek-V4.1-Flash reaches **990.3 tok/s**.
- **Low-bit computation and PCIe communication.** SM120 profiles use NVFP4 operations and model-specific FP8, NVFP4 or INT8 collectives. Selected kernels accumulate in FP32 to reduce the risk of overflow. In three same-hardware comparisons, enabling quantized communication increased throughput by **19.9%–42.0%**.
- **Communication-aware QAD for GLM-5.3**. QAD accounts for NVFP4 weight and activation scaling and cross-GPU communication errors. It outperforms the original model on **10 of 12 benchmarks** (24,298 questions), with an average score of **67.86 vs. 66.81 (+1.04)**.
- **One image, eight deployment profiles.** Use `--mode auto` to identify checkpoints and `--dry-run` to preview launch plans on a CPU. Unmatched checkpoints fall back to native SGLang.

<h2 id="benchmarks">Benchmarks</h2>

<details markdown="1">
<summary><strong>1. Real Agent Replay Benchmarks vs. SGLang v1.0.1</strong></summary>

All evaluations run on identically configured clusters of PCIe-connected SM120 GPUs under real long-context coding Agent replay with 6 unified SLO gates (TTFT P50/P75/P90/P99 &lt; 4/8/12/30 s; TPOT P50/P99 &lt; 18.18/40 ms). A star (&#42;) marks a throughput ratio against a reference run that failed at least one SLO gate.

| Model | Evaluation Metric | SGLang v1.0.1 (Aligned · Minimal Patch) | Meta-Infer | Gain |
| --- | --- | --- | --- | --- |
| **GLM-5.3** | Max SLO-compliant throughput | 73.2 tok/s | **530.6 tok/s** | **7.25× goodput** |
| **GLM-5.3** | Matched root-session concurrency | 145.3 tok/s · TTFT P99 42.58 s · TPOT P99 35.38 ms | **404.7 tok/s · TTFT P99 6.18 s · TPOT P99 27.16 ms** | **2.79× throughput · TTFT P99 -85.5% · TPOT P99 -23.2%** |
| **Step-5** | Max SLO-compliant throughput | No passing run (reference: 44.7 tok/s · TPOT P99 78.6 ms) | **430.5 tok/s · TPOT P99 15.5 ms** | **9.63×\* throughput · SLO met** |
| **Step-5** | Matched root-session concurrency | 44.7 tok/s · TTFT P99 24.09 s · TPOT P99 78.6 ms | **92.5 tok/s · TTFT P99 4.57 s · TPOT P99 8.2 ms** | **2.07× throughput · TTFT P99 -81.0% · TPOT P99 -89.6%** |
| **GLM-5.3-Flash** | Max SLO-compliant throughput | Failed SLO (reference: 188.1 tok/s · TPOT P99 83.8 ms) | **952.0 tok/s · TPOT P99 32.8 ms** | **5.06×\* throughput · TPOT P99 -60.9%** |
| **GLM-5.3-Flash** | Matched root-session concurrency | 188.1 tok/s · TTFT P99 13.30 s · TPOT P99 83.8 ms | **327.2 tok/s · TTFT P99 2.04 s · TPOT P99 12.5 ms** | **1.74× throughput · TTFT P99 -84.7% · TPOT P99 -85.1%** |
| **DeepSeek-V4.1-Flash** | Max SLO-compliant throughput | 389.6 tok/s | **990.3 tok/s** | **2.54× goodput** |
| **DeepSeek-V4.1-Flash** | Matched root-session concurrency | 560.9 tok/s · TTFT P99 5.28 s · TPOT P99 100.5 ms | **932.8 tok/s · TTFT P99 6.01 s · TPOT P99 38.8 ms** | **1.66× throughput · TTFT P99 +13.8% · TPOT P99 -61.4%** |

</details>

<details markdown="1">
<summary><strong>2. PCIe Quantized Collectives Ablation (On Top of Meta-Infer System Optimizations)</strong></summary>

| Model | Base Communication + Meta-Infer | Quantized Collectives + Meta-Infer | Net Gain |
| --- | --- | --- | --- |
| **GLM-5.3-Flash** | 1.00× baseline | **1.42×** output · +33% concurrency | **+41.96% Output** · TPOT P99 -5.5% |
| **GLM-5.3** | 1.00× baseline | **1.30×** throughput | **+29.5% Throughput** · Latency -22.8% |
| **Step-5** | TTFT P50 5.31 s (above the 4 s target) | **TTFT P50 3.91 s** (meets the TTFT P50 target) | **+19.88% Output** · TTFT P50 -26.3% / P95 -31.8% |

</details>

<details markdown="1">
<summary><strong>3. GLM-5.3 Accuracy with Communication-Aware QAD</strong></summary>

Evaluated under the full low-bit compute + quantized-communication stack across **12 benchmarks (24,298 questions)** spanning coding, long-context retrieval, reasoning, strict instruction following, and agentic automation:

| Benchmark | Questions | Official GLM-5.3 | Meta-Infer QAD (NVFP4) | Delta |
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
| **HLE (Text-only)** | 2,158 | 39.94 | **40.92** | **+0.98** |
| **ARC-AGI-2** | 120 | 23.89 | **30.79** | **+6.90** |
| **12-Benchmark Average** | **24,298** | **66.81** | **67.86** | **+1.04** |

QAD scores higher on **10/12** benchmarks. The mean difference uses the 12 individual deltas before rounding.

</details>

<h2 id="supported-models">Supported Models &amp; Deployment Profiles</h2>

The shared base pins SGLang v1.0.0. GLM-5.4 uses a [separate runtime](docs/getting-started/dependencies.md) in the same image. The agent replay comparisons in Table 1 use SGLang v1.0.1 as the baseline. Each role or replica runs in its own container from `metainfer:all`. Multi-node PD profiles include a `--role router` entry point.

| Model | `--model` | Deployment Topology | Key Optimizations |
| --- | --- | --- | --- |
| **GLM-5.3 NVFP4** | `glm53` | 3×8 GPUs (2P1D + Router) | Uneven PP (`18/21/21/18`), 464B FP4 KV, `fused_sm120` indexer, 16-row b12x/CUTLASS dispatch, DCP4 verify sharding |
| **[GLM-5.4 NVFP4](docs/deployment/serving.md#glm54)** | `glm54-nvfp4` | 3×8 GPUs (2P1D + Router) | 1M context per request, three prefill stages (4/8/4 GPUs), NVFP4 KV cache, prefill HiCache, TP8 decode with DCP4 |
| **Step-5 NVFP4** | `step5` | 2×8 GPUs (1P1D + Router) | Heterogeneous P→D KV transfer (`TP4×PP2 → TP8`), custom SM120 CUDA kernels (`warp_moe.cu`, `direct_fp8.cu`), suffix speculative decoding |
| **HY4 NVFP4** | `hy4` | 3×8 GPUs (2P1D + Router) | 432B NVFP4 KV, `dfly` in-stream verification + 30-bucket CUDA Graph, head-of-line KV backfill, `silu_fp8` fusion |
| **[HY4.1 Flash NVFP4](docs/deployment/serving.md#hy41-flash)** | `hy41-flash` | 1×8 GPUs (1P1D + Router) | TP2/PP2/CP2/EP2 prefill, TP4 decode, DFly 2.1 (1 anchor + 4 draft tokens), BF16 Engram, FP8 KV cache |
| **[GLM-5.3-Flash FP8](docs/reference/glm53-flash.md)** | `glm53-flash-fp8` | 1×8 GPUs | Interleaved CP8, 16K chunks, `sm12x_moe_op` W4A4 small-batch experts, `kda_owner_kernels`, HiCache tiered prefix cache |
| **[GLM-5.3-Flash NVFP4](docs/reference/glm53-flash.md)** | `glm53-flash-nvfp4` | 1×8 GPUs (Dual 4-GPU replicas) | 320B FP4 KV (`flash_fp4_reader` / `tilelang_kernel`), `nvfp4_collectives.cu`, `kda_replayssm_spec_decode` |
| **[DeepSeek-V4.1-Flash](docs/reference/deepseek-v41-flash.md)** | `dsv41-flash` | 1×8 GPUs | NUMA-pinned TP8/EP4, `dsv41_context_parallel` pre-gather quantization, `dsv41_cp_fp8_collectives` grouped FP8 reduction |

<h2 id="key-optimizations">Key Optimizations &amp; Operator Suite</h2>

The eight deployment profiles draw on a shared collection of **559 patch files** and **45 CUDA/C++ files** (16 `.cu` sources and 29 `.cuh` headers). Each profile selects the patches it needs. The table groups the optimizations into six operator families. The results below come from separate tests with different workloads and baselines. They cannot be added together to estimate end-to-end performance.

| Category | Core Repository Modules | Measured Impact |
| --- | --- | --- |
| **SM120 Attention &amp; Indexing** | `fused_sm120` (`sm120_dsa_indexer.cuh`), `sparse_mla_sm120`, `flash_fp4_reader`, `tilelang_kernel`, Step-5 `direct_fp8.cu` / `index_fp8.cu` / `tile.cu` / `scoring_sm120` | The fused indexer reduced TTFT P50 by **1.694 s** at 512K H95. Sparse MLA with 99 KB of shared memory achieved a **1.32×** speedup. TileLang DSA throughput rose **4.4%** at 128K. |
| **MoE &amp; Dynamic Dispatch** | `glm53_b12x_decode`, `glm53_b12x_prefill`, `sm12x_moe_op`, `b12x_shared_mxfp4_op`, `weight_tma_hook`, Step-5 `warp_moe.cu` / `route.cu` / `balance.cu` | Routing batches of up to 16 rows to b12x and larger batches to CUTLASS reduced tile padding by 87% and improved small-batch performance by **7.61%**. |
| **PCIe Quantized Collectives** | `int8_all_reduce.cu`, `quantized_collectives`, `nvfp4_collectives.cu` (`owner.cu` / `vocab.cu`), `dsv41_context_parallel`, `dsv41_cp_fp8_collectives`, `quantized_rs`, `packed_route_ag` | Quantized transfers with local FP32 accumulation increased GLM-5.3 prefill throughput by **27.4%–29.5%**. CP address folding reduced addressing time by **70.6%**. |
| **Asymmetric Compact KV** | `glm_fp4_cache` (464B), `hy4_nvfp4_kv` (432B), `glm_flash_fp4` (320B), `glm_fp4_staging.cuh`, `fp4_kv` / `fp8_kv` | The cache quantizes NoPE and retains RoPE in BF16. In the tested configurations, KV storage per token fell by **at least 43%** and KV pool capacity increased to **7.8–18.8×** the baseline. |
| **Activation &amp; Projection Fusion** | `silu_fp8`, `fused_owner_epilogue`, `lowm_tma`, `kda_owner_kernels`, GDN `BV=16`, Attention Sink 9→1 fusion | Fusion reduced intermediate memory traffic. KDA projection speedup was **1.8–2.0×** and GDN latency fell by **17.6%**. |
| **Speculative &amp; Graph Execution** | `dfly`, `dcp_verify_indexer_rows`, `kda_replayssm_spec_decode`, `hot_whole_suffix`, `request_suffix_draft`, `sharded_mtp_top1`, 30-bucket CUDA Graph + Overlap | Suffix speculation increased Step-5 throughput by **59.5%–62.7%** at 512K. HY4 eight-way decode throughput rose **16.2%** and agent TTFT P90 fell by **51.7%**. |

<h2 id="quickstart">Quickstart</h2>

### 1. Preview a Launch Plan (CPU-Only, No GPU Required)

```bash
python3 -m metainfer --model hy4 --role decode --host 192.0.2.12 \
  --interface eth0 --ib mlx5_0 --dry-run

python3 -m metainfer --model step5 --role router \
  --prefill-host 192.0.2.10 --decode-host 192.0.2.12 --dry-run
```

### 2. Build the Unified Image

Requires Linux amd64 with Docker Buildx, Python 3.10+, Make, Bash, `tar`, `curl`, and `sha256sum` (no GPU or weights required at build time).

```bash
make image
docker run --rm metainfer:all --list-models
```

The default build uses `metainfer:all`. For a [versioned archive](docs/developer-guide/release.md), set `IMAGE` to the exact tag printed by `docker load`. Keep the previous tag available for rollback.

Verify that `native: true` and all eight profiles report `packaged: true`. See the [Build Guide](docs/getting-started/build.md) for selective or offline builds.

### 3. Serve a Model

```bash
export WEIGHTS=/absolute/path/to/checkpoint
docker run --rm --init --gpus 1 --shm-size 4g \
  -p 127.0.0.1:30000:30000 -v "$WEIGHTS:/model:ro" "${IMAGE:-metainfer:all}" \
  --mode native --model-path /model --host 0.0.0.0 --port 30000 -- --tp-size 1
```

Query the OpenAI-compatible endpoint:

```bash
curl -fsS http://127.0.0.1:30000/health &&
curl -fsS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"/model","messages":[{"role":"user","content":"What is 2 + 3?"}],"max_tokens":64}'
```

For multi-node 1P1D / 2P1D recipes and `--trust-remote-code` guidance, see the [Serving Guide](docs/deployment/serving.md) and [Step-5 Deployment](docs/deployment/step5.md).

## Verification &amp; Documentation

- `make test` — Fast CPU verification of model detection, launch plans, and routing contracts.
- `make replay` — Full patch-chain replay verification against [pinned upstream sources](docs/getting-started/dependencies.md).
- `make verify` — Container-isolated activation check across all eight deployment profiles.
- `make smoke` — GPU smoke test for engine imports, operators, and router startup.

Explore the full docs: [Quickstart](docs/getting-started/quickstart.md) · [Troubleshooting](docs/getting-started/troubleshooting.md) · [Architecture &amp; Docs Index](docs/README.md) · [Optimization Details](docs/reference/optimizations.md) · [KV Cache Layouts](docs/reference/kv-cache-layout.md) · [Benchmarks](benchmarks/README.md) · [Contributing](CONTRIBUTING.md)

## Citation

If you find Meta-Infer useful in your research or production deployments, please cite:

```bibtex
@software{metainfer2026,
  title  = {Meta-Infer: Long-Context LLM Inference on PCIe-Connected GPUs},
  author = {MetaStone},
  year   = {2026},
  url    = {https://github.com/Meta-Stone-AI/Meta-Infer}
}
```

## License &amp; Acknowledgements

Meta-Infer is licensed under the [Apache 2.0 License](LICENSE). See [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and [BSD-3-Clause](patches/common/LICENSE-BSD-3-Clause) for third-party attributions. We build upon and gratefully acknowledge [SGLang](https://github.com/sgl-project/sglang) and [FlashInfer](https://github.com/flashinfer-ai/flashinfer).
