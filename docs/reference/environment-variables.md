# Environment variables

[English](environment-variables.md) · [简体中文](environment-variables.zh-CN.md)

[Documentation](../README.md) · [Build dependencies](../getting-started/dependencies.md)

The 8 [deployment profiles](../../models/README.md) set 325 distinct environment variables. This reference also covers all 372 entries in the [project registry](../../metainfer/env_names.py).

Each row shows explicit assignments by profile and role. Values are strings. The type column describes how the reader interprets them. An unspecified value means the profile leaves the setting to the runtime.

The [runtime](../../mi_runtime/__init__.py) sets `METAINFER_MODEL` and `METAINFER_ROLE`. It also sets `METAINFER_KV_ROW_BYTES` when the model declares a KV row width. The engine adapter configures caches, network interfaces, devices, and model options. Run [`--dry-run`](../deployment/routing.md) to inspect the resulting `env`.

The [launcher](../../metainfer/env.py) gives explicit values in the launch plan precedence over inherited variables, including empty strings.

[dsv41-flash](../../models/deepseek/profiles/dsv41-flash.json) · [glm53](../../models/glm53/profiles/glm53.json) · [glm53-flash-fp8](../../models/glm53_flash/profiles/glm53-flash-fp8.json) · [glm53-flash-nvfp4](../../models/glm53_flash/profiles/glm53-flash-nvfp4.json) · [glm54-nvfp4](../../models/glm54/profiles/glm54-nvfp4.json) · [hy4](../../models/hy4/profiles/hy4.json) · [hy41-flash](../../models/hy41_flash/profiles/hy41-flash.json) · [step5](../../models/step5/profiles/step5.json)

## Launch settings

| Variable | Type or unit | Values by profile and role |
|---|---|---|
| `METAINFER_BUILD_METADATA_DIR` | Directory | Unspecified |
| `METAINFER_BUILD_VARIANT` | String | Unspecified |
| `METAINFER_ENABLE_REQUEST_LIFECYCLE_LOG` | Boolean | Unspecified |
| `METAINFER_HY4_ROUTER` | Router name | Unspecified |
| `METAINFER_KV_ROW_BYTES` | Integer, bytes per row | Unspecified |
| `METAINFER_MODEL` | Profile ID | Unspecified |
| `METAINFER_PARALLEL_PROMPT_ENCODE_IDS_ONLY` | Boolean | Unspecified |
| `METAINFER_PARALLEL_PROMPT_ENCODE_MAX_CHUNKS` | Integer, blocks | Unspecified |
| `METAINFER_REVISION` | String | Unspecified |
| `METAINFER_ROLE` | Process role | Unspecified |
| `METAINFER_UNIBOOST_ALPHA_US_PER_TOKEN` | Float, µs per token | Unspecified |
| `METAINFER_USE_UNIFIED_RUNTIME` | Boolean | Unspecified |
| `METAINFER_VERSION` | String | Unspecified |

## Build and source replay

| Variable | Type or unit | Values by profile and role |
|---|---|---|
| `METAINFER_DSV41_SOURCE_DIR` | Directory | Unspecified |
| `METAINFER_FLASHINFER_SOURCE_DIR` | Directory | Unspecified |
| `METAINFER_FLASH_FP8_SOURCE_DIR` | Directory | Unspecified |
| `METAINFER_FLASH_NVFP4_SOURCE_DIR` | Directory | Unspecified |
| `METAINFER_GLM54_SOURCE_DIR` | Directory | Unspecified |
| `METAINFER_INT8_ALL_REDUCE_BUILD_DIR` | Directory | Unspecified |
| `METAINFER_STEP5_ARCHIVE` | tar.gz archive | Unspecified |
| `METAINFER_STEP5_PREVIEW_SOURCE_DIR` | Directory | Unspecified |

## Quantized communication

Use the same sites and quantization settings on every rank in a group. Per-site row thresholds override the global threshold. [Supported sites](../../patches/common/sglang/srt/distributed/device_communicators/quantized_collectives.py) include `cp_ag`, `cp_rs`, `dp_ag`, `dp_ag_partial`, `dp_rs`, `dp_slice`.

| Variable | Type or unit | Values by profile and role |
|---|---|---|
| `METAINFER_ENABLE_INT8_ALL_REDUCE` | Boolean | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_INT8_ALL_REDUCE_ENABLE_SELF_TEST` | Boolean | `glm53/prefill` = `1`<br>`glm53/decode` = `1` |
| `METAINFER_INT8_ALL_REDUCE_ENABLE_TRACE` | Boolean | `glm53/prefill` = `0`<br>`glm53/decode` = `0` |
| `METAINFER_INT8_ALL_REDUCE_HIDDEN_SIZE` | Integer, hidden size | Unspecified |
| `METAINFER_INT8_ALL_REDUCE_LIB_DIR` | Directory | `glm53/prefill` = `/opt/meta-infer/lib/int8_all_reduce`<br>`glm53/decode` = `/opt/meta-infer/lib/int8_all_reduce` |
| `METAINFER_INT8_ALL_REDUCE_MAX_TOKENS` | Integer, tokens | Unspecified |
| `METAINFER_INT8_ALL_REDUCE_MIN_MIB` | Integer, MiB | `glm53/prefill` = `16`<br>`glm53/decode` = `16` |
| `METAINFER_INT8_ALL_REDUCE_TRACE_ALL` | String | `glm53/prefill` = `0`<br>`glm53/decode` = `0` |
| `METAINFER_INT8_ALL_REDUCE_TRACE_MIN_BYTES` | String | `glm53/prefill` = `4194304`<br>`glm53/decode` = `4194304` |
| `METAINFER_INT8_ALL_REDUCE_VARIANT` | Implementation name | Unspecified |
| `METAINFER_QUANT_COMM_CHECK_INTERVAL` | Check every N calls outside graph capture, 0 disables checks | `glm53/prefill` = `0` |
| `METAINFER_QUANT_COMM_DTYPE` | fp8 or int8 | `hy4/prefill` = `fp8` |
| `METAINFER_QUANT_COMM_ENABLE_DRAFT` | Boolean | Unspecified |
| `METAINFER_QUANT_COMM_GROUP_SIZE` | Power of two ≥ 16 | `hy4/prefill` = `128` |
| `METAINFER_QUANT_COMM_MIN_ROWS` | Integer, rows | `glm53/prefill` = `1` |
| `METAINFER_QUANT_COMM_MIN_ROWS_CP_AG` | Integer, rows | Unspecified |
| `METAINFER_QUANT_COMM_MIN_ROWS_CP_RS` | Integer, rows | `glm53/prefill` = `1024`<br>`glm53/decode` = `0`<br>`hy4/prefill` = `896` |
| `METAINFER_QUANT_COMM_MIN_ROWS_DP_AG` | Integer, rows | Unspecified |
| `METAINFER_QUANT_COMM_MIN_ROWS_DP_AG_PARTIAL` | Integer, rows | Unspecified |
| `METAINFER_QUANT_COMM_MIN_ROWS_DP_RS` | Integer, rows | Unspecified |
| `METAINFER_QUANT_COMM_MIN_ROWS_DP_SLICE` | Integer, rows | Unspecified |
| `METAINFER_QUANT_COMM_PRESERVE_RESIDUAL` | Boolean | Unspecified |
| `METAINFER_QUANT_COMM_SITES` | off, all, or comma-separated sites | `glm53/prefill` = `cp_ag,cp_rs`<br>`glm53/decode` = `off`<br>`hy4/prefill` = `cp_rs` |

## GLM-5.4

| Variable | Type or unit | Values by profile and role |
|---|---|---|
| `METAINFER_GLM54_ALL_REDUCE_GROUP_SIZE` | Integer | `glm54-nvfp4/prefill-0` = `64` |
| `METAINFER_GLM54_BOUNDARY_COLLECTIVE_MODE` | Mode | `glm54-nvfp4/prefill-0` = `quarter` |
| `METAINFER_GLM54_BOUNDARY_VALIDATION_MODE` | Mode | `glm54-nvfp4/prefill-0` = `first` |
| `METAINFER_GLM54_CODA_WAVE_MAX_ROWS` | Integer, rows | `glm54-nvfp4/prefill-0` = `312` |
| `METAINFER_GLM54_CODA_WIDE_MAX_ROWS` | Integer, rows | `glm54-nvfp4/prefill-0` = `156` |
| `METAINFER_GLM54_CP_KV_PACK_MODE` | Mode | `glm54-nvfp4/prefill-1` = `check` |
| `METAINFER_GLM54_DCP_INT8_MIN_ROWS` | Integer, rows | `glm54-nvfp4/decode` = `12` |
| `METAINFER_GLM54_DCP_REDUCE_MODE` | Mode | `glm54-nvfp4/decode` = `check` |
| `METAINFER_GLM54_DECODE_CUTLASS_MODE` | Mode | `glm54-nvfp4/decode` = `trace` |
| `METAINFER_GLM54_DECODE_INDEXER_MIN_ROWS` | Integer, rows | `glm54-nvfp4/decode` = `32` |
| `METAINFER_GLM54_DECODE_INDEXER_MODE` | Mode | `glm54-nvfp4/decode` = `both` |
| `METAINFER_GLM54_DECODE_SILU_FP8_MODE` | Mode | `glm54-nvfp4/decode` = `check` |
| `METAINFER_GLM54_ENABLE_BOUNDARY_ALL_REDUCE` | Boolean | `glm54-nvfp4/prefill-0` = `1` |
| `METAINFER_GLM54_ENABLE_BOUNDARY_NORM` | Boolean | `glm54-nvfp4/prefill-0` = `1` |
| `METAINFER_GLM54_ENABLE_BOUNDARY_SPLIT` | Boolean | `glm54-nvfp4/prefill-0` = `1` |
| `METAINFER_GLM54_ENABLE_BOUNDED_SHORTEST_PREFILL` | Boolean | `glm54-nvfp4/prefill` = `1`<br>`glm54-nvfp4/decode` = `1` |
| `METAINFER_GLM54_ENABLE_DCP_HOST_CACHE` | Boolean | `glm54-nvfp4/prefill` = `1` |
| `METAINFER_GLM54_ENABLE_DEVICE_CALIBRATION` | Boolean | `glm54-nvfp4/prefill-0` = `1` |
| `METAINFER_GLM54_ENABLE_EAGER_SHARED_EXPERTS` | Boolean | `glm54-nvfp4/prefill` = `1` |
| `METAINFER_GLM54_ENABLE_LOCAL_ROUTING` | Boolean | `glm54-nvfp4/prefill-1` = `1` |
| `METAINFER_GLM54_ENABLE_LONG_CONTEXT_CALIBRATION` | Boolean | `glm54-nvfp4/prefill-0` = `1` |
| `METAINFER_GLM54_ENABLE_LOSSY_PEER_COPY` | Boolean | Unspecified |
| `METAINFER_GLM54_ENABLE_NVFP4_KV` | Boolean | `glm54-nvfp4/prefill` = `1`<br>`glm54-nvfp4/decode` = `1` |
| `METAINFER_GLM54_ENABLE_ONLINE_FP8_ATTENTION` | Boolean | `glm54-nvfp4/prefill` = `1`<br>`glm54-nvfp4/decode` = `1` |
| `METAINFER_GLM54_ENABLE_ONLINE_FP8_SHARED_EXPERTS` | Boolean | `glm54-nvfp4/prefill` = `1`<br>`glm54-nvfp4/decode` = `1` |
| `METAINFER_GLM54_ENABLE_PIPELINE_TIMING` | Boolean | `glm54-nvfp4/prefill` = `1` |
| `METAINFER_GLM54_ENABLE_REPLICA_CHECK` | Boolean | `glm54-nvfp4/decode` = `1` |
| `METAINFER_GLM54_ENABLE_TOPK_DELTA` | Boolean | `glm54-nvfp4/prefill-0` = `1` |
| `METAINFER_GLM54_GEMM_TILE16_STAGES` | Integer | `glm54-nvfp4/decode` = `3` |
| `METAINFER_GLM54_GEMM_TILE8_STAGES` | Integer | `glm54-nvfp4/decode` = `4` |
| `METAINFER_GLM54_INDEXER_SPLIT_MIN_ROWS` | Integer, rows | `glm54-nvfp4/prefill-0` = `1024` |
| `METAINFER_GLM54_INDEXER_SPLIT_MIN_TOKENS` | Integer, tokens | `glm54-nvfp4/prefill-0` = `32768` |
| `METAINFER_GLM54_KV_LOOKAHEAD_MODE` | Mode | `glm54-nvfp4/prefill-1` = `first` |
| `METAINFER_GLM54_LOOP_ALL_GATHER_MODE` | Mode | `glm54-nvfp4/prefill-1` = `dual` |
| `METAINFER_GLM54_LOOP_COLLECTIVE_MIN_ROWS` | Integer, rows | `glm54-nvfp4/prefill-1` = `3072` |
| `METAINFER_GLM54_LOOP_REDUCE_SCATTER_MODE` | Mode | `glm54-nvfp4/prefill-1` = `skew` |
| `METAINFER_GLM54_LOOP_VALIDATION_MODE` | Mode | `glm54-nvfp4/prefill-1` = `first` |
| `METAINFER_GLM54_NVFP4_MOE_GROUP_MIN_ROWS` | Integer, rows | `glm54-nvfp4/decode` = `20` |
| `METAINFER_GLM54_NVFP4_MOE_MAX_ROWS` | Integer, rows | `glm54-nvfp4/decode` = `64` |
| `METAINFER_GLM54_NVFP4_MOE_MIN_ROWS` | Integer, rows | `glm54-nvfp4/decode` = `2` |
| `METAINFER_GLM54_NVFP4_MOE_MODE` | Mode | `glm54-nvfp4/decode` = `verified` |
| `METAINFER_GLM54_NVFP4_MOE_ROW_LIST` | Comma-separated row counts | Unspecified |
| `METAINFER_GLM54_NVFP4_MOE_VARIANT_MIN_ROWS` | Integer, rows | `glm54-nvfp4/decode` = `20` |
| `METAINFER_GLM54_NVFP4_MOE_VARIANT_MODE` | Mode | `glm54-nvfp4/decode` = `pairhint` |
| `METAINFER_GLM54_PEER_COPY_MIN_ROWS` | Integer, rows | `glm54-nvfp4/prefill-0` = `3072` |
| `METAINFER_GLM54_PEER_COPY_MODE` | Mode | `glm54-nvfp4/prefill-0` = `duo2` |
| `METAINFER_GLM54_PEER_COPY_VALIDATION_MODE` | Mode | `glm54-nvfp4/prefill-0` = `first` |
| `METAINFER_GLM54_PIPELINE_ROUTE_MODE` | Mode | `glm54-nvfp4/prefill` = `both` |
| `METAINFER_GLM54_PREFIX_REUSE_MIB` | Integer, MiB | `glm54-nvfp4/prefill-1` = `5760` |
| `METAINFER_GLM54_PRELUDE_WAVE_MAX_ROWS` | Integer, rows | `glm54-nvfp4/prefill-0` = `152` |
| `METAINFER_GLM54_PRELUDE_WIDE_MAX_ROWS` | Integer, rows | `glm54-nvfp4/prefill-0` = `308` |
| `METAINFER_GLM54_REDUCE_SCATTER_GROUP_SIZE` | Integer | `glm54-nvfp4/prefill-1` = `64` |
| `METAINFER_GLM54_RETAIN_SUFFIX_MIN_PREFIX_TOKENS` | Integer, tokens | `glm54-nvfp4/prefill` = `15360` |
| `METAINFER_GLM54_RUNTIME_DIR` | Directory | Unspecified |
| `METAINFER_GLM54_SHARED_EXPERT_MAX_ROWS` | Integer, rows | `glm54-nvfp4/prefill-0` = `6528`<br>`glm54-nvfp4/prefill-1` = `8192` |
| `METAINFER_GLM54_SHARED_EXPERT_MIN_ROWS` | Integer, rows | `glm54-nvfp4/prefill` = `3072` |
| `METAINFER_GLM54_SHARED_EXPERT_OVERLAP_MODE` | Mode | `glm54-nvfp4/prefill` = `event` |
| `METAINFER_GLM54_SPARSE_MLA_BLOCK_HEADS` | Integer | `glm54-nvfp4/prefill-1` = `32` |
| `METAINFER_GLM54_SPARSE_MLA_CORRECTION` | Integer | `glm54-nvfp4/prefill-0` = `0` |
| `METAINFER_GLM54_SPARSE_MLA_HEAD16_MODE` | Mode | `glm54-nvfp4/prefill-0` = `check` |
| `METAINFER_GLM54_SPARSE_MLA_MAX_RELATIVE_ERROR` | Relative error limit | `glm54-nvfp4/prefill-0` = `0.045` |
| `METAINFER_GLM54_SPARSE_MLA_RESIDUAL_MODE` | Mode | `glm54-nvfp4/prefill-0` = `sample` |
| `METAINFER_GLM54_SPARSE_MLA_TILE_CONFIG` | Heads, block size, stages, warps | `glm54-nvfp4/prefill-0` = `16,32,2,4` |
| `METAINFER_GLM54_TOPK_PACK_MODE` | Mode | `glm54-nvfp4/prefill-0` = `check` |

## GLM-5.3

| Variable | Type or unit | Values by profile and role |
|---|---|---|
| `METAINFER_GLM53_ATTN_TOPK_LIMIT` | String | `glm53/prefill` = `2048`<br>`glm53/decode` = `2048` |
| `METAINFER_GLM53_DCP_HANDOFF_DIR` | Directory | Unspecified |
| `METAINFER_GLM53_DCP_HANDOFF_SHARDS` | Integer, shards | `glm53/prefill` = `8`<br>`glm53/decode` = `4` |
| `METAINFER_GLM53_DCP_MERGE_CHUNK_ROWS` | Integer, rows | `glm53/decode` = `512` |
| `METAINFER_GLM53_DCP_VERIFY_INDEXER_ROWS_MODE` | off, check, on, audit, or grouped | `glm53/decode` = `on` |
| `METAINFER_GLM53_DECODE_HIERARCHY_MAX_ROWS` | Integer, rows | `glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_ATTN_ALL_REDUCE_SPLIT` | Boolean | `glm53/prefill` = `0`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_B12X_MOE_DECODE` | Boolean | `glm53/prefill` = `0`<br>`glm53/decode` = `1` |
| `METAINFER_GLM53_ENABLE_B12X_MOE_PREFILL` | Boolean | `glm53/prefill` = `1` |
| `METAINFER_GLM53_ENABLE_B12X_NVFP4_MICRO_KERNELS` | Boolean | `glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_CAPTURE_BARRIER` | Boolean | `glm53/prefill` = `0`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_CP_FP4_ALL_GATHER` | Boolean | `glm53/prefill` = `1` |
| `METAINFER_GLM53_ENABLE_CP_FP4_PCIE_REDUCE_SCATTER` | Boolean | `glm53/prefill` = `0`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_CP_FP4_REDUCE_SCATTER_QUANT` | Boolean | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_CP_FP4_SHARED_EXPERT_OVERLAP` | Boolean | `glm53/prefill` = `1` |
| `METAINFER_GLM53_ENABLE_CP_FP8_KV_ALL_GATHER` | Boolean | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_DCP_HANDOFF_OBSERVER` | Boolean | `glm53/prefill` = `0`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_DCP_PACK_PINNED_METADATA` | Boolean | `glm53/prefill` = `1` |
| `METAINFER_GLM53_ENABLE_DCP_PACK_TRANSFER_STREAM` | Boolean | `glm53/prefill` = `1` |
| `METAINFER_GLM53_ENABLE_DCP_PD` | Boolean | `glm53/decode` = `1` |
| `METAINFER_GLM53_ENABLE_DCP_WK_TINY_GEMM` | Boolean | `glm53/decode` = `1` |
| `METAINFER_GLM53_ENABLE_DIRECT_QUERY_PREPARATION` | Boolean | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_FUSED_INT8_ALL_REDUCE` | Boolean | `glm53/prefill` = `0` |
| `METAINFER_GLM53_ENABLE_FUSED_STRIDED_MQA` | Boolean | `glm53/prefill` = `1` |
| `METAINFER_GLM53_ENABLE_HISPARSE_COMPACT_INDEX_K` | Boolean | `glm53/decode` = `1` |
| `METAINFER_GLM53_ENABLE_INDEXER_BATCH_PLAN` | Boolean | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_INDEXER_WAVE_ROW_LIMIT` | Boolean | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_MOE_ALL_REDUCE_SIDE_STREAM` | Boolean | Unspecified |
| `METAINFER_GLM53_ENABLE_MOE_CHUNK_TIMING` | Boolean | Unspecified |
| `METAINFER_GLM53_ENABLE_PREFILL_ATTN_ONLINE_FP8` | Boolean | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_SHARED_EXPERT_ONLINE_FP8` | Boolean | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_SM120_DCP_ATTENTION` | Boolean | `glm53/decode` = `1` |
| `METAINFER_GLM53_ENABLE_SPARSE_MLA_PREFILL` | Boolean | `glm53/prefill` = `0`<br>`glm53/decode` = `1` |
| `METAINFER_GLM53_ENABLE_STATEFUL_ASSISTANT_STOP` | Boolean | `glm53/prefill` = `0`<br>`glm53/decode` = `1` |
| `METAINFER_GLM53_ENABLE_TOPK_PAGE_VIEW` | Boolean | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_TOPK_UNIT_METADATA` | Boolean | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_FUSED_INT8_ALL_REDUCE_MAX_TOKENS` | Integer, tokens | Unspecified |
| `METAINFER_GLM53_FUSED_STRIDED_MQA_BATCH_CONTROL_FILE` | File path | `glm53/prefill` = `/sgl-workspace/sglang/python/sglang/srt/layers/attention/dsa/fused_sm120/batched.enabled` |
| `METAINFER_GLM53_FUSED_STRIDED_MQA_CONTROL_FILE` | File path | Unspecified |
| `METAINFER_GLM53_INDEXER_CHUNK_ROWS` | Integer, rows | `glm53/prefill` = `1024`<br>`glm53/decode` = `1024` |
| `METAINFER_GLM53_MOE_CHUNK_CONFIG_FILE` | File path | Unspecified |
| `METAINFER_GLM53_MOE_CHUNK_MIN_TOKENS` | Integer, tokens | Unspecified |
| `METAINFER_GLM53_MOE_NUM_CHUNKS` | Integer, blocks | `glm53/prefill` = `0`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_SPARSE_MLA_PREFILL_BLOCK_N` | Integer | Unspecified |
| `METAINFER_GLM53_SPARSE_MLA_PREFILL_NUM_STAGES` | Integer | Unspecified |
| `METAINFER_GLM53_SPARSE_MLA_PREFILL_NUM_WARPS` | Integer | Unspecified |

## GLM-5.3 Flash

| Variable | Type or unit | Values by profile and role |
|---|---|---|
| `METAINFER_GLM_FLASH_B12X` | Boolean | `glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_CP4_WIRE6_MIN_GLOBAL_ROWS` | Integer, rows | `glm53-flash-nvfp4/standalone` = `3840` |
| `METAINFER_GLM_FLASH_CP_FP8_ALL_GATHER_MIN_ROWS` | Integer, rows | `glm53-flash-fp8/standalone` = `256`<br>`glm53-flash-nvfp4/standalone` = `256` |
| `METAINFER_GLM_FLASH_CP_FP8_ALL_GATHER_MODE` | Mode | `glm53-flash-fp8/standalone` = `all`<br>`glm53-flash-nvfp4/standalone` = `all` |
| `METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_BLOCK_COLS` | Integer, columns | `glm53-flash-fp8/standalone` = `1024`<br>`glm53-flash-nvfp4/standalone` = `1024` |
| `METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_MIN_ROWS` | Integer, rows | `glm53-flash-fp8/standalone` = `256`<br>`glm53-flash-nvfp4/standalone` = `256` |
| `METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_MODE` | Mode | `glm53-flash-fp8/standalone` = `all`<br>`glm53-flash-nvfp4/standalone` = `all` |
| `METAINFER_GLM_FLASH_CP_MOVE_LOG_DIR` | Directory | Unspecified |
| `METAINFER_GLM_FLASH_CP_PERMUTATION_MODE` | Mode | `glm53-flash-fp8/standalone` = `all`<br>`glm53-flash-nvfp4/standalone` = `all` |
| `METAINFER_GLM_FLASH_DRAFT_FP8` | Boolean | `glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_DRAFT_LAST_NVFP4` | String | `glm53-flash-nvfp4/standalone` = `on` |
| `METAINFER_GLM_FLASH_ENABLE_CP4_WIRE6` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_CP_CONCAT_ELISION` | Boolean | `glm53-flash-fp8/standalone` = `on`<br>`glm53-flash-nvfp4/standalone` = `on` |
| `METAINFER_GLM_FLASH_ENABLE_CP_FP4_ALL_GATHER` | Boolean | `glm53-flash-fp8/standalone` = `0`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_ENABLE_CP_MOVE` | Boolean | `glm53-flash-fp8/standalone` = `on`<br>`glm53-flash-nvfp4/standalone` = `on` |
| `METAINFER_GLM_FLASH_ENABLE_CP_MOVE_CHECK` | Boolean | `glm53-flash-fp8/standalone` = `0`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_ENABLE_DRAFT_COMPARISON` | Boolean | Unspecified |
| `METAINFER_GLM_FLASH_ENABLE_HOT_WHOLE_SUFFIX` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_KDA_FUSED_REDUCE_SCATTER` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_KDA_OWNER` | Boolean | `glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_ENABLE_KDA_PERSISTENT_WEIGHTS` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_LOW_M_TMA` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_MOE_FP8_PARTIALS` | Boolean | `glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_ALL_REDUCE` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_CALIBRATION` | Boolean | Unspecified |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_CP` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_CP_ALL_GATHER` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_CP_REDUCE_SCATTER` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_GATE` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_KV` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_LOGITS` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_SHARED_ADD` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_SPLIT_ADD` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_REDUCED_GREEDY_HEAD` | Boolean | `glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_ENABLE_SM12X_MOE` | Boolean | `glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_ENABLE_TP4_FUSED_MOE_ALL_SHAPES` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_TUNED_PCIE` | Boolean | `glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_KDA_FP8_MIN_TOKENS` | Integer, tokens | `glm53-flash-fp8/standalone` = `2048`<br>`glm53-flash-nvfp4/standalone` = `2048` |
| `METAINFER_GLM_FLASH_KDA_FP8_MODE` | Mode | `glm53-flash-fp8/standalone` = `all`<br>`glm53-flash-nvfp4/standalone` = `all` |
| `METAINFER_GLM_FLASH_KDA_OWNER_CHECK_LIMIT` | Integer | `glm53-flash-fp8/standalone` = `0`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_KDA_OWNER_CHECK_TRIGGER_FILE` | File path | `glm53-flash-nvfp4/standalone` = `/var/log/meta-infer/check-arm` |
| `METAINFER_GLM_FLASH_KDA_OWNER_LOG_DIR` | Directory | `glm53-flash-fp8/standalone` = `/var/log/meta-infer/kda-owner`<br>`glm53-flash-nvfp4/standalone` = `/var/log/meta-infer/kda-owner` |
| `METAINFER_GLM_FLASH_KV_FP4` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_LOW_M_TMA_CHECK_LIMIT` | Integer | `glm53-flash-nvfp4/standalone` = `84` |
| `METAINFER_GLM_FLASH_LOW_M_TMA_CHECK_TRIGGER_FILE` | File path | `glm53-flash-nvfp4/standalone` = `/var/log/meta-infer/lowm-check-arm` |
| `METAINFER_GLM_FLASH_LOW_M_TMA_LOG_DIR` | Directory | `glm53-flash-nvfp4/standalone` = `/var/log/meta-infer/lowm-tma` |
| `METAINFER_GLM_FLASH_MOE_FP8_PARTIALS_MIN_TOKENS` | Integer, tokens | `glm53-flash-fp8/standalone` = `2048`<br>`glm53-flash-nvfp4/standalone` = `2048` |
| `METAINFER_GLM_FLASH_NVFP4_ALL_REDUCE_MIN_ROWS` | Integer, rows | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_NVFP4_COMM_MODE` | Mode | `glm53-flash-nvfp4/standalone` = `dynamic` |
| `METAINFER_GLM_FLASH_NVFP4_LIBRARY_PATH` | File path | Unspecified |
| `METAINFER_GLM_FLASH_PCIE_CONFIG_PATH` | File path | `glm53-flash-nvfp4/standalone` = `/opt/meta-infer/glm_flash/sm12x/pcie_complete_configs.json` |
| `METAINFER_GLM_FLASH_SM12X_LOG_DIR` | Directory | `glm53-flash-fp8/standalone` = `/var/log/meta-infer/sm12x`<br>`glm53-flash-nvfp4/standalone` = `/var/log/meta-infer/sm12x` |
| `METAINFER_GLM_FLASH_TP4_DRAFT_NVFP4` | Boolean | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_TP4_DRAFT_NVFP4_MAX_ROWS` | Integer, rows | `glm53-flash-nvfp4/standalone` = `24` |
| `METAINFER_GLM_FLASH_WEIGHT_TMA_CHECK_LIMIT` | Integer | `glm53-flash-fp8/standalone` = `0`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_WEIGHT_TMA_CHECK_TRIGGER_FILE` | File path | `glm53-flash-fp8/standalone` = `/var/log/meta-infer/weight-tma-armed`<br>`glm53-flash-nvfp4/standalone` = `/var/log/meta-infer/weight-tma-armed` |
| `METAINFER_GLM_FLASH_WEIGHT_TMA_LOG_DIR` | Directory | `glm53-flash-fp8/standalone` = `/var/log/meta-infer/weight-tma`<br>`glm53-flash-nvfp4/standalone` = `/var/log/meta-infer/weight-tma` |

## HY4

| Variable | Type or unit | Values by profile and role |
|---|---|---|
| `METAINFER_HY4_DCP_MLA32_TILE` | Comma-separated integers | `hy4/decode` = `32,32,8,2,2` |
| `METAINFER_HY4_DECODE_B12X_MAX_ROWS` | Integer, rows | `hy4/decode` = `154` |
| `METAINFER_HY4_DECODE_BACKFILL_LIMIT` | Integer, 0–4 | `hy4/decode` = `2` |
| `METAINFER_HY4_DECODE_INDEX_ROW_SHARDING_MODE` | Mode, shadow or enabled | `hy4/decode` = `enabled` |
| `METAINFER_HY4_ENABLE_B12X_INDEXER` | Boolean | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_BF16_SHARED_EXPERT_CP` | Boolean | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_DCP4_OPTIMIZATIONS` | Boolean | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_COMPACT_VERIFY_METADATA` | Boolean | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_DCP4` | Boolean | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_DECODE_RADIX_CACHE` | Boolean | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_DRAFT_HEAD_FP8` | Boolean | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_DRAFT_PACK_GATHER` | Boolean | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_FP8` | Boolean | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_PD` | Boolean | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_TRITON` | Boolean | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_FLASHINFER_PREFILL` | Boolean | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_FUSED_SHARED_ACTIVATION_FP8` | Boolean | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_MOONCAKE_DCP_ARRAYS` | Boolean | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_NVFP4_BF16_DRAFT` | Boolean | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_NVFP4_MLA_KV` | Boolean | `hy4/prefill` = `1`<br>`hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_NVFP4_ROUTED_SCALE_CORRECTION` | Boolean | `hy4/prefill` = `1`<br>`hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_PACKED_CP` | Boolean | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_PP_EARLY_LAST_KV` | Boolean | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_PREFILL_FUSED_CP_UNPACK` | Boolean | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_PREFILL_FUSED_INDEXER` | Boolean | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_PREFILL_LOCAL_CP_GRAPH` | Boolean | `hy4/prefill` = `0` |
| `METAINFER_HY4_ENABLE_REPLICATED_PD_CP` | Boolean | `hy4/prefill` = `1`<br>`hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_STABLE_PP_CHUNK` | Boolean | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_VISION_CP_ITEM_DP` | Boolean | `hy4/prefill` = `1` |
| `METAINFER_HY4_FLASH_DUMP_DIR` | Directory | Unspecified |
| `METAINFER_HY4_IHC_DECODE_POLICY` | hpc, triton, mode, or batch | `hy4/prefill` = `mode`<br>`hy4/decode` = `triton` |
| `METAINFER_HY4_IHC_LIB_PATH` | File path | `hy4/prefill` = `/opt/meta-infer/hy4-official/hpc_ihc_sm120.so`<br>`hy4/decode` = `/opt/meta-infer/hy4-official/hpc_ihc_sm120.so` |
| `METAINFER_HY4_IHC_PRE_MIN_TOKENS` | Integer, tokens | Unspecified |
| `METAINFER_HY4_PREFILL_ALIGNMENT_CONTROL_FILE` | File path | `hy4/prefill` = `/hy4-align/control/arm` |
| `METAINFER_HY4_PREFILL_FUSED_INDEXER_CONTROL_FILE` | File path | `hy4/prefill` = `/opt/meta-infer/controls/hy4/fused_prefill_indexer.enabled` |

## HY4.1 Flash

| Variable | Type or unit | Values by profile and role |
|---|---|---|
| `METAINFER_HY41_FLASH_CP_AUDIT` | Boolean | `hy41-flash/prefill` = `0`<br>`hy41-flash/decode` = `0` |
| `METAINFER_HY41_FLASH_CP_IHC` | Boolean | `hy41-flash/prefill` = `1` |
| `METAINFER_HY41_FLASH_DEFER_VERIFY` | Boolean | `hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_DUMP_DIR` | Directory | Unspecified |
| `METAINFER_HY41_FLASH_ENABLE_PP2` | Boolean | `hy41-flash/prefill` = `1` |
| `METAINFER_HY41_FLASH_ENABLE_PREFILL_CP` | Boolean | `hy41-flash/prefill` = `1` |
| `METAINFER_HY41_FLASH_ENGRAM_IPC` | Boolean | `hy41-flash/prefill` = `0`<br>`hy41-flash/decode` = `0` |
| `METAINFER_HY41_FLASH_FP8_ALL_GATHER` | Boolean | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_FP8_ALL_REDUCE` | Boolean | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_FP8_INDEX` | Boolean | Unspecified |
| `METAINFER_HY41_FLASH_FP8_TRANSFER` | Boolean | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_FUSE_ADD` | Boolean | Unspecified |
| `METAINFER_HY41_FLASH_LATENT` | fp8 or bf16 | Unspecified |
| `METAINFER_HY41_FLASH_NARROW_GEMM` | Boolean | Unspecified |
| `METAINFER_HY41_FLASH_NARROW_GEMM_W5` | Boolean | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_OUTPUT` | fp8 or bf16 | Unspecified |
| `METAINFER_HY41_FLASH_PACK_KV` | Boolean | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_PD_AUDIT` | Boolean | `hy41-flash/decode` = `0` |
| `METAINFER_HY41_FLASH_PD_CP` | Boolean | `hy41-flash/prefill` = `1` |
| `METAINFER_HY41_FLASH_PD_DFLY` | Boolean | `hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_PICK` | Boolean | Unspecified |
| `METAINFER_HY41_FLASH_PROJECTION_DTYPE` | fp8 or bf16 | `hy41-flash/prefill` = `fp8`<br>`hy41-flash/decode` = `fp8` |
| `METAINFER_HY41_FLASH_SHARED_EXPERT_W5` | Boolean | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_SM120_PREFILL` | Boolean | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_SMALL_FP8` | Boolean | Unspecified |
| `METAINFER_HY41_FLASH_TAIL_AUDIT` | Boolean | `hy41-flash/prefill` = `0`<br>`hy41-flash/decode` = `0` |
| `METAINFER_HY41_FLASH_TRANSFER_INDEX_TAIL` | Boolean | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_WIDE_NARROW_GEMM_W5` | Boolean | `hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_WIDE_SHARED_EXPERT_W5` | Boolean | `hy41-flash/decode` = `1` |

## DeepSeek V4.1 Flash

| Variable | Type or unit | Values by profile and role |
|---|---|---|
| `METAINFER_DSV41_BODY_ROWS` | Integer, rows | Unspecified |
| `METAINFER_DSV41_BODY_SIZES` | String | Unspecified |
| `METAINFER_DSV41_CP_IRREGULAR` | String | Unspecified |
| `METAINFER_DSV41_CP_MXFP8_LOG_DIR` | Directory | `dsv41-flash/standalone` = `/var/log/meta-infer/dsv41-cp` |
| `METAINFER_DSV41_CP_PIPELINE` | String | Unspecified |
| `METAINFER_DSV41_DENSE` | String | Unspecified |
| `METAINFER_DSV41_DENSE_TILES` | String | Unspecified |
| `METAINFER_DSV41_ENABLE_ADAPTIVE_PREFILL` | Boolean | Unspecified |
| `METAINFER_DSV41_ENABLE_CP_AG_QUANT` | Boolean | `dsv41-flash/standalone` = `0` |
| `METAINFER_DSV41_ENABLE_CP_AR_QUANT` | Boolean | `dsv41-flash/standalone` = `1` |
| `METAINFER_DSV41_ENABLE_CP_MXFP8` | Boolean | `dsv41-flash/standalone` = `1` |
| `METAINFER_DSV41_ENABLE_CP_MXFP8_AUDIT` | Boolean | Unspecified |
| `METAINFER_DSV41_ENABLE_CP_RS_QUANT` | Boolean | `dsv41-flash/standalone` = `1` |
| `METAINFER_DSV41_ENABLE_SHARED_EXPERT_OVERLAP` | Boolean | Unspecified |
| `METAINFER_DSV41_ENABLE_SHARED_OVERLAP` | Boolean | Unspecified |
| `METAINFER_DSV41_ENABLE_VISION_CP_DSPARK_REPLAY` | Boolean | `dsv41-flash/standalone` = `1` |
| `METAINFER_DSV41_HASH_HEADS` | String | Unspecified |
| `METAINFER_DSV41_HCMIX` | String | Unspecified |
| `METAINFER_DSV41_HC_OVERLAP` | String | Unspecified |
| `METAINFER_DSV41_INDEX` | String | Unspecified |
| `METAINFER_DSV41_LIVE` | String | Unspecified |
| `METAINFER_DSV41_MARKOV` | String | Unspecified |
| `METAINFER_DSV41_MOEGEMM` | String | Unspecified |
| `METAINFER_DSV41_PACK_VERIFY` | String | Unspecified |
| `METAINFER_DSV41_POLICY_ACTIVE` | String | Unspecified |
| `METAINFER_DSV41_POLICY_BURST` | String | Unspecified |
| `METAINFER_DSV41_POLICY_CHUNK` | String | Unspecified |
| `METAINFER_DSV41_POLICY_COALESCE` | String | Unspecified |
| `METAINFER_DSV41_POLICY_DELAY_MIN` | String | Unspecified |
| `METAINFER_DSV41_POLICY_ENGRAM` | String | Unspecified |
| `METAINFER_DSV41_POLICY_HC_VERIFY` | String | Unspecified |
| `METAINFER_DSV41_POLICY_LATE` | String | Unspecified |
| `METAINFER_DSV41_POLICY_LIMIT` | String | Unspecified |
| `METAINFER_DSV41_POLICY_LIVE` | String | Unspecified |
| `METAINFER_DSV41_POLICY_MIN_STEPS` | String | Unspecified |
| `METAINFER_DSV41_POLICY_MTILE` | String | Unspecified |
| `METAINFER_DSV41_POLICY_PACKED` | String | Unspecified |
| `METAINFER_DSV41_POLICY_PROJECT` | String | Unspecified |
| `METAINFER_DSV41_POLICY_QUANTUM` | String | Unspecified |
| `METAINFER_DSV41_POLICY_RADIX` | String | Unspecified |
| `METAINFER_DSV41_POLICY_ROWS` | Integer, rows | Unspecified |
| `METAINFER_DSV41_POLICY_SLOPE` | String | Unspecified |
| `METAINFER_DSV41_POLICY_SPLIT_AFTER` | String | Unspecified |
| `METAINFER_DSV41_POLICY_TARGET` | String | Unspecified |
| `METAINFER_DSV41_POLICY_TERMINAL` | String | Unspecified |
| `METAINFER_DSV41_POLICY_THRESHOLD` | String | Unspecified |
| `METAINFER_DSV41_POLICY_VOCAB` | String | Unspecified |
| `METAINFER_DSV41_POLICY_WAVES` | String | Unspecified |
| `METAINFER_DSV41_PREFILL` | String | Unspecified |
| `METAINFER_DSV41_PREFILL_QUERY` | String | Unspecified |
| `METAINFER_DSV41_PREFILL_READ` | String | Unspecified |
| `METAINFER_DSV41_REDUCE` | String | Unspecified |
| `METAINFER_DSV41_ROUTES` | String | Unspecified |
| `METAINFER_DSV41_ROWS` | Integer, rows | Unspecified |
| `METAINFER_DSV41_SEGMENT_MAX_BS` | String | Unspecified |
| `METAINFER_DSV41_TAIL_MAX_BS` | String | Unspecified |
| `METAINFER_DSV41_TARGET` | String | Unspecified |
| `METAINFER_DSV41_TARGET_TILE` | String | Unspecified |
| `METAINFER_DSV41_TOKEN_CACHE` | String | Unspecified |
| `METAINFER_DSV41_TRANSFER` | String | Unspecified |
| `METAINFER_DSV41_TRIM` | String | Unspecified |
| `METAINFER_DSV41_TRIM_PUBLICATION` | String | Unspecified |
| `METAINFER_DSV41_VERIFY_EARLY` | String | Unspecified |
| `METAINFER_DSV41_VERIFY_INDEX` | String | Unspecified |
| `METAINFER_DSV41_VOCAB` | String | Unspecified |

## Step5

| Variable | Type or unit | Values by profile and role |
|---|---|---|
| `METAINFER_STEP5_CP_DEBUG_MODE` | Mode | Unspecified |
| `METAINFER_STEP5_CP_MOE_TRANSPORT` | Mode | `step5/prefill` = `nvfp4_direct` |
| `METAINFER_STEP5_ENABLE_CP_FUSED_REORDER` | Boolean | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_CP_KV_FP8` | Boolean | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_CP_PREFILL_BATCHED_SELECTION` | Boolean | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_CP_PREFILL_INDEX_OVERLAP` | Boolean | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_EXACT_CHAT_CHUNKS` | Boolean | Unspecified |
| `METAINFER_STEP5_ENABLE_EXPERT_BALANCING` | Boolean | `step5/decode` = `1` |
| `METAINFER_STEP5_ENABLE_FP8_DENSE_LINEAR` | Boolean | `step5/prefill` = `1`<br>`step5/decode` = `1` |
| `METAINFER_STEP5_ENABLE_HETEROGENEOUS_PD` | Boolean | `step5/prefill` = `1`<br>`step5/decode` = `1` |
| `METAINFER_STEP5_ENABLE_NVFP4_DECODE_SPLIT_KV` | Boolean | `step5/decode` = `1` |
| `METAINFER_STEP5_ENABLE_NVFP4_PREFILL_FP8` | Boolean | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_PP_EARLY_PROXY_SEND` | Boolean | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_PP_HOST_OUTPUT_REUSE` | Boolean | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_PP_HOST_OUTPUT_STREAM` | Boolean | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_PP_LOCAL_OUTPUT_ACK` | Boolean | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_PREFILL_SWA_BRANCH_RETENTION` | Boolean | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_SELECTION_PRECOMPILE` | Boolean | Unspecified |
| `METAINFER_STEP5_ENABLE_SM120_NVFP4_MOE_TUNING` | Boolean | `step5/decode` = `1` |
| `METAINFER_STEP5_ENABLE_SM120_PREFILL_FP4_LONG_QK` | Boolean | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_SM120_PREFILL_FP4_QK` | Boolean | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_SM120_PREFILL_VALUE_UNPACK` | Boolean | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_SWA_FP8_DIRECT` | Boolean | `step5/decode` = `1` |
| `METAINFER_STEP5_ENABLE_SWA_KV_FP8` | Boolean | `step5/prefill` = `1`<br>`step5/decode` = `1` |
| `METAINFER_STEP5_ENABLE_TEXT_TOKEN_IDS` | Boolean | Unspecified |
| `METAINFER_STEP5_ENABLE_WIDE_SUFFIX_PROPOSALS` | Boolean | Unspecified |
| `METAINFER_STEP5_EXPERT_BALANCE_HOME_ONLY` | Boolean | Unspecified |
| `METAINFER_STEP5_FFN_GRAPH_CHECK_LEVEL` | Integer, check level | Unspecified |
| `METAINFER_STEP5_PP_TRANSPORT` | Mode | `step5/prefill` = `fp8` |
| `METAINFER_STEP5_PREFILL_FP8_LAYER_CACHE_LIMIT` | Integer, layers | `step5/prefill` = `2` |
| `METAINFER_STEP5_STREAM_MOE_CONFIG_ID` | Integer | `step5/decode` = `405` |
| `METAINFER_STEP5_WARP_MOE_CONFIG_ID` | Integer | `step5/decode` = `102` |

## Engine and system settings

These settings retain their upstream names. Behavior depends on the component version and runtime environment.

| Variable | Values by profile and role |
|---|---|
| `CUDA_CACHE_PATH` | `hy4/prefill` = `/tmp/mi-hy4/cuda`<br>`hy4/decode` = `/tmp/mi-hy4/cuda` |
| `FLASHINFER_AUTOTUNE_DIR` | `dsv41-flash/standalone` = `/opt/dsv41/cache/autotune` |
| `FLASHINFER_B12X_STATIC_COMPACT_CUTOVER_PAIRS` | `hy4/decode` = `896` |
| `FLASHINFER_WORKSPACE_BASE` | `glm53-flash-nvfp4/standalone` = `/var/log/meta-infer`<br>`hy4/prefill` = `/tmp/mi-hy4/flashinfer`<br>`hy4/decode` = `/tmp/mi-hy4/flashinfer` |
| `GLOO_DEVICE_TRANSPORT` | `step5/prefill` = `TCP`<br>`step5/decode` = `TCP` |
| `HF_HUB_OFFLINE` | `dsv41-flash/standalone` = `1`<br>`glm54-nvfp4/prefill` = `1`<br>`glm54-nvfp4/decode` = `1`<br>`step5/prefill` = `1`<br>`step5/decode` = `1` |
| `HOME` | `hy4/prefill` = `/tmp/mi-hy4/home`<br>`hy4/decode` = `/tmp/mi-hy4/home` |
| `MC_MTU` | `hy4/prefill` = `1024`<br>`hy4/decode` = `1024` |
| `NCCL_CUMEM_ENABLE` | `glm53/prefill` = `1`<br>`glm53/decode` = `1` |
| `NCCL_DEBUG` | `dsv41-flash/standalone` = `WARN`<br>`glm53/prefill` = `INFO`<br>`glm53/decode` = `INFO`<br>`glm53-flash-fp8/standalone` = `WARN`<br>`glm53-flash-nvfp4/standalone` = `WARN`<br>`hy4/prefill` = `INFO`<br>`hy4/decode` = `WARN`<br>`step5/prefill` = `INFO`<br>`step5/decode` = `INFO` |
| `NCCL_DEBUG_SUBSYS` | `glm53/prefill` = `INIT,NET`<br>`glm53/decode` = `INIT,NET`<br>`hy4/prefill` = `INIT,NET`<br>`step5/prefill` = `INIT`<br>`step5/decode` = `INIT` |
| `NCCL_IB_DISABLE` | `glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `1` |
| `NCCL_IB_QPS_PER_CONNECTION` | `hy4/prefill` = `4`<br>`hy4/decode` = `4` |
| `NCCL_IB_RETRY_CNT` | `glm53/prefill` = `7`<br>`glm53/decode` = `7` |
| `NCCL_IB_SPLIT_DATA_ON_QPS` | `hy4/prefill` = `1`<br>`hy4/decode` = `1` |
| `NCCL_IB_TIMEOUT` | `glm53/prefill` = `22`<br>`glm53/decode` = `22` |
| `NCCL_MAX_CTAS` | `glm53/prefill` = `8`<br>`hy4/prefill` = `32`<br>`step5/prefill` = `8`<br>`step5/decode` = `12` |
| `NCCL_MIN_CTAS` | `glm53/prefill` = `8`<br>`hy4/prefill` = `32`<br>`step5/prefill` = `8`<br>`step5/decode` = `12` |
| `NCCL_MIN_NCHANNELS` | `glm53-flash-fp8/standalone` = `8`<br>`glm53-flash-nvfp4/standalone` = `8` |
| `NCCL_NET` | `glm53/prefill` = `IB`<br>`glm53/decode` = `IB`<br>`hy4/prefill` = `IB` |
| `NCCL_NET_DISABLE_INTRA` | `dsv41-flash/standalone` = `1`<br>`glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `1` |
| `NCCL_P2P_LEVEL` | `dsv41-flash/standalone` = `SYS`<br>`glm53/prefill` = `SYS`<br>`glm53/decode` = `SYS`<br>`glm53-flash-fp8/standalone` = `SYS`<br>`glm53-flash-nvfp4/standalone` = `SYS`<br>`glm54-nvfp4/prefill` = `SYS`<br>`hy4/prefill` = `SYS`<br>`hy4/decode` = `SYS`<br>`hy41-flash/prefill` = `SYS`<br>`hy41-flash/decode` = `SYS`<br>`step5/prefill` = `SYS`<br>`step5/decode` = `SYS` |
| `NCCL_PROTO` | `hy4/prefill` = `SIMPLE` |
| `NCCL_SHM_DISABLE` | `dsv41-flash/standalone` = `0`<br>`glm53-flash-fp8/standalone` = `0`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `OMP_NUM_THREADS` | `glm53-flash-fp8/standalone` = `8`<br>`glm53-flash-nvfp4/standalone` = `8` |
| `PATH` | `step5/prefill` = `/opt/sglang/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin`<br>`step5/decode` = `/opt/sglang/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin` |
| `PYTHONDONTWRITEBYTECODE` | `glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `1` |
| `PYTHONHASHSEED` | `glm53-flash-fp8/standalone` = `315078677`<br>`glm53-flash-nvfp4/standalone` = `42` |
| `PYTHONPATH` | `hy4/prefill` = `/opt/meta-infer/hy4-prefill`<br>`hy4/decode` = `/opt/meta-infer/hy4-decode` |
| `PYTORCH_CUDA_ALLOC_CONF` | `glm53-flash-fp8/standalone` = `expandable_segments:True`<br>`glm53-flash-nvfp4/standalone` = `expandable_segments:True`<br>`step5/decode` = `max_split_size_mb:128` |
| `SGLANG_AUTO_NUMA_BIND` | `glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `1` |
| `SGLANG_CACHE_DIR` | `dsv41-flash/standalone` = `/opt/dsv41/cache/sglang`<br>`hy4/prefill` = `/tmp/mi-hy4/sglang`<br>`hy4/decode` = `/tmp/mi-hy4/sglang` |
| `SGLANG_CRASH_ON_NUMA_BIND_FAILURE` | `glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `1` |
| `SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER` | `glm53/prefill` = `0`<br>`glm53/decode` = `0`<br>`glm54-nvfp4/prefill` = `1`<br>`glm54-nvfp4/decode` = `1` |
| `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` | `glm53/prefill` = `1800`<br>`glm53/decode` = `1800`<br>`glm54-nvfp4/prefill` = `3600`<br>`glm54-nvfp4/decode` = `3600`<br>`step5/prefill` = `180`<br>`step5/decode` = `180` |
| `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` | `glm53/prefill` = `1800`<br>`glm53/decode` = `1800`<br>`glm54-nvfp4/prefill` = `3600`<br>`glm54-nvfp4/decode` = `3600`<br>`hy4/decode` = `900`<br>`step5/prefill` = `240`<br>`step5/decode` = `240` |
| `SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES` | `hy41-flash/prefill` = `16384`<br>`hy41-flash/decode` = `16384` |
| `SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX` | `step5/prefill` = `1` |
| `SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION` | `glm53/decode` = `0.02` |
| `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE` | `dsv41-flash/standalone` = `1` |
| `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION` | `glm53/prefill` = `0`<br>`glm53/decode` = `0`<br>`hy4/prefill` = `0`<br>`hy4/decode` = `0` |
| `SGLANG_ENABLE_PCIE_IPC_ALLREDUCE` | `dsv41-flash/standalone` = `1`<br>`glm53/decode` = `1`<br>`glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `1`<br>`glm54-nvfp4/decode` = `1`<br>`hy4/decode` = `1`<br>`hy41-flash/prefill` = `0`<br>`hy41-flash/decode` = `1`<br>`step5/decode` = `1` |
| `SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD` | `glm53/prefill` = `1` |
| `SGLANG_ENABLE_PP_SPEC` | `step5/prefill` = `1` |
| `SGLANG_FLASHINFER_AUTOTUNE_EXTEND` | `glm53/prefill` = `0`<br>`glm53/decode` = `1` |
| `SGLANG_FLASHINFER_MOE_FUSED_FINALIZE` | `hy4/decode` = `0`<br>`hy41-flash/prefill` = `0`<br>`hy41-flash/decode` = `1`<br>`step5/prefill` = `0`<br>`step5/decode` = `1` |
| `SGLANG_FP8_PAGED_MQA_LOGITS_TORCH` | `dsv41-flash/standalone` = `0` |
| `SGLANG_GDN_CHUNK_H_BV` | `glm53-flash-fp8/standalone` = `16`<br>`glm53-flash-nvfp4/standalone` = `16` |
| `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM` | `step5/prefill` = `1` |
| `SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH` | `glm53/decode` = `1` |
| `SGLANG_NUMA_BIND_V2` | `glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `1` |
| `SGLANG_OPT_DEEPGEMM_HC_PRENORM` | `glm53-flash-fp8/standalone` = `0`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `SGLANG_OPT_FUSED_KDA_VERIFY` | `glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `1` |
| `SGLANG_PARALLEL_PROMPT_ENCODE` | `glm53/prefill` = `0`<br>`glm53/decode` = `1`<br>`step5/prefill` = `1`<br>`step5/decode` = `1` |
| `SGLANG_PCIE_IPC_MAX_NUMEL` | `dsv41-flash/standalone` = `41943040`<br>`glm53-flash-fp8/standalone` = `262144`<br>`glm53-flash-nvfp4/standalone` = `786432`<br>`hy41-flash/prefill` = `1105920`<br>`hy41-flash/decode` = `1105920`<br>`step5/decode` = `638976` |
| `SGLANG_PP_COMM_OVERLAP` | `glm53/prefill` = `1`<br>`glm53/decode` = `1`<br>`step5/prefill` = `1`<br>`step5/decode` = `1` |
| `SGLANG_PP_LAYER_PARTITION` | `glm53/prefill` = `18,21,21,18`<br>`glm53/decode` = `18,21,21,18`<br>`glm54-nvfp4/prefill` = `26,56,24`<br>`glm54-nvfp4/decode` = `26,56,24`<br>`step5/prefill` = `52,40` |
| `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM` | `hy4/prefill` = `1` |
| `SGLANG_PROFILE_V2` | `dsv41-flash/standalone` = `0`<br>`glm53-flash-fp8/standalone` = `0`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `SGLANG_RUST_SERVER` | `glm54-nvfp4/prefill` = `0`<br>`glm54-nvfp4/decode` = `0` |
| `SGLANG_SET_CPU_AFFINITY` | `glm53-flash-fp8/standalone` = `0`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `SGLANG_SIMULATE_ACC_LEN` | `dsv41-flash/standalone` = `-1` |
| `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS` | `dsv41-flash/standalone` = `0` |
| `SGLANG_SIMULATE_UNIFORM_EXPERTS` | `dsv41-flash/standalone` = `0` |
| `SGLANG_SM120_FLASHMLA_BACKEND` | `dsv41-flash/standalone` = `flashinfer` |
| `SGLANG_STEP5_QUANTIZE_BF16_MOE` | `step5/prefill` = `1`<br>`step5/decode` = `1` |
| `SGLANG_TIMEOUT_KEEP_ALIVE` | `step5/prefill` = `180`<br>`step5/decode` = `180` |
| `SGLANG_TOPK_V2_MODE` | `glm54-nvfp4/prefill-0` = `2` |
| `SGLANG_TORCH_PROFILER_DIR` | `glm53-flash-fp8/standalone` = `/tmp/mi-profiler`<br>`glm53-flash-nvfp4/standalone` = `/tmp/mi-profiler` |
| `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND` | `step5/prefill` = `python`<br>`step5/decode` = `python` |
| `TILELANG_CACHE_DIR` | `hy4/prefill` = `/tmp/mi-hy4/tilelang`<br>`hy4/decode` = `/tmp/mi-hy4/tilelang` |
| `TORCHINDUCTOR_CACHE_DIR` | `hy4/prefill` = `/tmp/mi-hy4/inductor`<br>`hy4/decode` = `/tmp/mi-hy4/inductor` |
| `TORCH_EXTENSIONS_DIR` | `hy4/prefill` = `/tmp/mi-hy4/torch-extensions`<br>`hy4/decode` = `/tmp/mi-hy4/torch-extensions` |
| `TRANSFORMERS_OFFLINE` | `dsv41-flash/standalone` = `1` |
| `TRITON_CACHE_DIR` | `hy4/prefill` = `/tmp/mi-hy4/triton`<br>`hy4/decode` = `/tmp/mi-hy4/triton` |
| `TVM_FFI_CACHE_DIR` | `hy4/prefill` = `/tmp/mi-hy4/tvm-ffi`<br>`hy4/decode` = `/tmp/mi-hy4/tvm-ffi` |
| `XDG_CACHE_HOME` | `hy4/prefill` = `/tmp/mi-hy4/xdg`<br>`hy4/decode` = `/tmp/mi-hy4/xdg` |

---

After changing a profile or registry entry, run `python3 tools/check_naming.py --write` from the repository root to regenerate both languages. Run `python3 tools/check_naming.py` to check for drift.
