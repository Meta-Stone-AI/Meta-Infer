# Trace a deployment profile to its kernels

[English](optimizations.md) · [简体中文](optimizations.zh-CN.md)

[Documentation](../README.md) · [Build requirements](../getting-started/build.md) · [Validation](../developer-guide/validation.md)

Start with the role's `options` and `env` in the [model package](../../models/README.md). Inspect the [launch plan](../../metainfer/plan.py) with `--dry-run`, then use the table to locate the implementation in your image. Preserve dispatch conditions and fallback paths. Test with representative inputs to confirm which kernel ran.

| Unified image profile | Build and activation | Checks |
| --- | --- | --- |
| `hy4`, `glm53` | The [installer](../../tools/install_single.py) combines [shared](../../patches/common/manifest.json), [HY4](../../models/hy4/patches/manifest.json) and [GLM-5.3](../../models/glm53/patches/manifest.json) manifests with [operator links](../../patches/operators.json) for prefill and decode. | [Activation and native isolation](../../tests/test_native_build.py) · [KV writes](../../tests/gpu/kv_writer.py) |
| `glm54-nvfp4` | [Full build stages](../../docker/Dockerfile.full) use [GLM-5.4 source files](../../models/glm54/inputs.lock) for the model’s own runtime and router. | [Three-host deployment and checks](../deployment/serving.md#glm54) |
| `hy41-flash` | The [packager](../../tools/bundle_variant.py) builds an isolated overlay on SGLang v1.0.0 from the [model manifest](../../models/hy41_flash/patches/manifest.json). | [Single-node deployment and checks](../deployment/serving.md#hy41-flash) |
| `dsv41-flash` | The [DeepSeek installer](../../tools/deepseek_install.py) applies a [separate manifest](../../models/deepseek/patches/manifest.json) to the original base. | [Configuration and patches](../../tests/test_deepseek.py) · [Communication benchmark](../../tests/gpu/bench_ds.py) |
| `step5` | The [builder](../../models/step5/build.py) reconstructs the [preview sources and patches](../../models/step5/source/patches.json). The [packager](../../models/step5/bundle.py) prepares the changes for activation in the Step5 runtime. | [Source replay](../../tests/test_step5_source.py) · [Two-node validation](../deployment/step5.md) |
| `glm53-flash-fp8`, `glm53-flash-nvfp4` | The [build](../../docker/Dockerfile.full) derives NVFP4 from FP8. The [packager](../../tools/bundle_flash.py) records each profile’s changes against the shared base for verification and activation at startup. | [Source and runtime checks](glm53-flash.md) · [Communication benchmark](../../tests/gpu/bench_flash.py) |

A manifest step with method `overlay` supplies a complete file. A `patch` step applies a diff to the previous result. Check the final output hash and the [activation path](../../metainfer/overlay.py). For older image layouts, see the five-runtime build.

## Shared mechanisms

Context parallelism (CP) splits long sequences across GPUs to reduce prefill work and memory use per GPU. Quantized activations can travel with routing assignments and scales. ReduceScatter leaves the reduced shard on the GPU that consumes it. Quantization and unpacking have a cost, so small batches and unsupported layouts use fallback paths.

During decode, models shard, compress or reuse the KV cache. Speculative decoding verifies multiple draft tokens in one target pass. Its benefit depends on acceptance length and batch size. The following sections describe how each model uses SGLang's parallelism, speculation, graph replay and caching.

## GLM-5.3 NVFP4

[Profile](../../models/glm53/profiles/glm53.json) · [Model patches](../../models/glm53/patches) · [KV benchmark](../../tests/gpu/bench_glm.py)

- **Prefill and handoff.** Two nodes run TP4, PP4 and interleaved CP4 with `SGLANG_PP_LAYER_PARTITION=18,21,21,18`. Mooncake transfers shards to TP8, DCP4 decode. Both sides must agree on the KV format.
- **Communication.** [Prefill dispatch](../../models/glm53/patches/sglang/srt/distributed/device_communicators/prefill_int8_all_reduce.py) checks the process group, tensor shape, address alignment and graph capture state before selecting [INT8 AllReduce](../../kernels/communication/int8_all_reduce.py).
- **Storage.** The [packing kernel](../../kernels/kv_cache/glm_fp4_cache.py) encodes 512 latent dimensions in 256 bytes, with 80 bytes of scales and 128 bytes of BF16 positional data. Each row shrinks from 656 to 464 bytes. Account for the index pool and check reconstruction error separately.
- **Indexing.** The [fused prefill indexer](../../kernels/attention/fused_sm120) selects candidates within request boundaries to reduce score matrix writes. For eligible batches of 8–12 requests, [decode verification](../../models/glm53/patches/sglang/srt/layers/attention/dsa/dcp_verify_indexer_rows.py) splits four rows per request across GPUs and maps them to local pages.
- **Sparse MLA.** The [attention adapter](../../models/glm53/patches/sglang/kernels/ops/attention/flash_mla_sm120.py.patch) dispatches [sparse MLA prefill](../../models/glm53/patches/sglang/kernels/ops/attention/sparse_mla_prefill_sm120.py). Exercise both `sparse_mla_prefill` and its fallback in the [kernel check](../../tests/gpu/sparse_mla_prefill.py).
- **Small batches.** Decode selects B12x for compatible layouts with 1–16 rows. Larger batches use the fallback. The profile caps concurrency at 12 requests and the main KV pool at 466,944 slots per GPU. TP4, EP4 prefill does not meet the TP8, EP1 decode conditions.

## GLM-5.4 NVFP4

Compare the [profile](../../models/glm54/profiles/glm54-nvfp4.json) with the [three-host layout](../deployment/serving.md#glm54). The [launch plan](../../models/glm54/plan.py) applies `rank_env` to each prefill host separately and selects the `boundary`, `loop` or `decode` tree under `/runtimes/glm54-nvfp4`. Use `--pp-stage-tp-sizes` and `--pp-stage-cp-sizes` to read the tensor and context parallelism of each prefill stage. The first and last stages keep complete sequences at stage boundaries. The loop stage splits query rows across eight GPUs and runs the same 28 layers twice.

- **[Indexing](../../models/glm54/patches/src/boundary/sglang/srt/layers/attention/dsa/dsa_indexer.py.patch).** The first and last stages distribute eligible long-query indexing over four GPUs even for uneven row counts. Padding for the gather is trimmed before attention. Compare index order on aligned and uneven chunks and verify that every rank enters the same collective.
- **[Sparse attention](../../models/glm54/patches/src/boundary/metainfer_glm54/sparse_mla_residual.py).** For eligible large batches, the prefill path uses dynamic FP8 for part of the calculation and retains BF16 for rotary positions. It samples rows against BF16 and recomputes the call in BF16 if the sampled relative norm error exceeds 0.045. Test the fallback and evaluate end-to-end quality separately.
- **[KV reuse](../../models/glm54/patches/src/loop/metainfer_glm54/kv_lookahead.py).** The loop stage reuses dequantized BF16 prefixes across passes with a budget of 5,760 MiB per GPU. Where reuse falls short, it can overlap reading and dequantizing the next layer’s NVFP4 history with communication. Compare cold and repeated prefixes. Check for simultaneous host-cache restores before attributing a delay to the GPU kernel.
- **[Decode](../../models/glm54/patches/src/decode/metainfer_glm54/nvfp4_moe.py).** Eight GPUs share the weights and groups of four shard the KV cache by token. For eligible batches of 2–64 rows, the [NVFP4 expert kernel](../../models/glm54/patches/src/decode/metainfer_glm54/nvfp4_moe.cu) must match FlashInfer before use. The grouped variant starts at 20 rows. Profile by the number of rows entering the operator. Speculative verification can produce several rows for one request.

## HY4 NVFP4

[Profile](../../models/hy4/profiles/hy4.json) · [Model patches](../../models/hy4/patches) · [Activation benchmark](../../tests/gpu/bench_hy4_activation.py)

- **Prefill.** [Expert input packing](../../models/hy4/patches/sglang/srt/models/hy4_nvfp4_packed_cp.py) combines NVFP4 activations, scales, routing weights and expert IDs so communication can overlap shared expert computation. At width 6,144, each row carries 3,520 bytes. Shared experts use [`silu_and_mul_quantize_fp8`](../../kernels/quantization/silu_fp8.py) to reduce intermediate writes.
- **Reductions.** CP4 attempts FP8 reduction at 896 or more output rows per GPU. The `all` setting in `/hy4-align/control/arm` selects only output projection, shared experts and CP reductions. Tokenization, long-input indexing and multi-graph workloads have separate dispatch conditions.
- **Decode.** The CLI retains `fp8_e4m3`. The [KV implementation](../../kernels/kv_cache/hy4_nvfp4_kv.py) selects the 432-byte layout with `METAINFER_HY4_ENABLE_NVFP4_MLA_KV=1`. DFLY uses blocks of four tokens with three drafts per step. Decode graphs cover up to 32 requests. The DCP4 profile tunes sparse MLA splits, fuses compatible attention sinks, and uses PCIe IPC for selected query sizes. Set the prefill control file to `all-gate` to include the FP8 attention gate or `all` to exclude it. [Bounded backfill](../../patches/common/sglang/srt/disaggregation/decode.py.patch) lets at most two later requests proceed while a large request waits for preallocation.

## HY4.1 Flash NVFP4

[Role settings](../../models/hy41_flash/profiles/hy41-flash.json) · [Launch plan](../../models/hy41_flash/plan.py) · [Single-node example](../../examples/hy41_flash.sh)

- `RadixArk/Hy4.1-flash-NVFP4` uses NVFP4 routed experts and BF16 Engram embeddings, dense MLPs and shared experts.
- Prefill uses TP2, PP2, CP2 and EP2. Decode uses TP4. Each worker uses four SM120 GPUs on the same host.
- The DFly 2.1 checkpoint specifies `dfly_block_size=8`. The decode profile sets `--speculative-dfly-block-size 5` for a verification window of one anchor and four draft tokens.
- Both workers use an FP8 E4M3 KV cache with 64 tokens per page. Check the order of the two HCAs against local ranks in each container. Prefill assigns HCAs in the order 0, 1, 0, 1 and decode uses 0, 0, 1, 1.

## GLM-5.3 Flash FP8

[Profile](../../models/glm53_flash/profiles/glm53-flash-fp8.json) · [12 release targets](../../models/glm53_flash/optimizations/glm53-flash-fp8.json)

- **Prefill.** The base supports CP8, FP8 reductions and row-count-dependent quantization. A full chunk contains 16,384 tokens. [KDA projection](../../models/glm53_flash/optimizations/src/glm53_flash_fp8/frozen/kda_owner_ops.py) sends narrow inputs to the output owner and reuses quantized weights to avoid repeated reductions. Reserve memory for the weight cache.
- **Experts.** The [TMA path](../../models/glm53_flash/optimizations/src/glm53_flash_fp8/frozen/fused_moe.py) moves weights for eligible large FP8 down projections. Target MoE selects [W4A4](../../models/glm53_flash/optimizations/src/glm53_flash_fp8/frozen/sm12x_moe_op.py) for supported shapes with 1–64 rows. Large prefill chunks and draft execution retain FP8.
- **Capacity.** The HiCache ratio is 2. The KV limit is 1,114,112 tokens and the Mamba state pool holds 83 slots. State, graph and memory limits can reduce usable capacity.

## GLM-5.3 Flash NVFP4

[Profile](../../models/glm53_flash/profiles/glm53-flash-nvfp4.json) · [31 release targets](../../models/glm53_flash/optimizations/glm53-flash-nvfp4.json)

- **Long contexts.** With `METAINFER_GLM_FLASH_KV_FP4=1`, the [TileLang reader](../../models/glm53_flash/optimizations/src/glm53_flash_nvfp4/tp4_c) unpacks 256 bytes of data and 64 bytes of scales. This layout requires DCP1 and the model variant without rotary components.
- **Communication.** [INT6 dispatch](../../models/glm53_flash/optimizations/src/glm53_flash_nvfp4/tp4_c/0001-ops.patch) targets four GPUs with BF16 width 4,096. It handles 1,668 or 2,048 local rows for AllGather and 6,672 or 8,192 global rows for ReduceScatter. Each row occupies 3,328 bytes including scales. Other shapes retain the original dispatch.
- **Draft execution.** Graph warmup builds the EAGLE NVFP4 draft expert cache. The legacy target B12x path and FP8 draft are disabled. Restart after updating draft weights. Each replica handles separate sessions, so one request cannot pool both replicas' capacity.

## DeepSeek V4.1 Flash

[Profile](../../models/deepseek/profiles/dsv41-flash.json) · [Seven base targets](../../models/deepseek/patches/manifest.json) · [Runtime guide](deepseek-v41-flash.md)

- **Expert inputs.** The [MXFP8 transport](../../models/deepseek/patches/moe_transport.py.patch) quantizes locally before exchange and reuses quantized inputs for shared and routed experts. Routing stays in BF16. The target model requires CP8, EP4, width 5,120 and aligned prefill rows.
- **Reductions.** [FP8 collectives](../../models/deepseek/patches) exchange and reduce groups of 128 channels. Large AllReduce operations also use quantization. Standalone quantized AllGather is disabled. Check errors separately where data undergoes two quantization steps.
- **Scheduling.** [Adaptive prefill](../../models/deepseek/patches/scheduler.py.patch) protects up to eight decode steps after long prefills. Small queues of long requests can wait up to twelve additional steps. Idle workers admit work immediately.
- **Decode.** The [unified profile](../../models/deepseek/__init__.py) uses DSPARK with five drafts and an anchor in each six-token verification window.

## Step5 NVFP4

[Profile](../../models/step5/profiles/step5.json) · [Role adapter](../../models/step5/plan.py) · [Artifact manifest](../../models/step5/files.json)

- Prefill uses TP4, CP4, and PP2 with a 52/40 layer split. Decode uses TP8 and supports up to 26 running requests. The role adapter maps eight GPUs to four RDMA devices per role. Check device ordering and KV handoff on both nodes.
- Check expert placement and precompilation before launch. Follow the [two-node guide](../deployment/step5.md) to verify standard and streaming requests through the router.

## Modify and validate a kernel

Preview parameter changes with `--dry-run` and preserve role boundaries. Identify the starting files in the manifest. In an isolated environment, verify the hash, layout and numerical result at each step before timing the kernel. Avoid bulk formatting in `models/*/optimizations/src` and `patches/common/optimizations`. Measure prefill throughput, time to first token, inter-token latency and sustained concurrency separately. A smaller payload alone does not establish a speedup.
