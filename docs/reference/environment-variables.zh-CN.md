# 环境变量参考

[English](environment-variables.md) · [简体中文](environment-variables.zh-CN.md)

[文档首页](../README.zh-CN.md) · [依赖与离线回放](../getting-started/dependencies.zh-CN.md)

本页列出 8 份[部署配方](../../models/README.zh-CN.md)使用的 325 个环境变量，并覆盖[项目注册表](../../metainfer/env_names.py)中的 372 个设置。

每行按配方和角色列出显式赋值。环境变量以字符串传递，类型列说明读取方式。未指定表示配方没有写入该键。运行时默认值见对应实现。

[统一运行时](../../mi_runtime/__init__.py)设置 `METAINFER_MODEL`、`METAINFER_ROLE`，在模型声明 KV 行宽时设置 `METAINFER_KV_ROW_BYTES`。引擎适配器按部署方式调整缓存目录、网卡、设备和模型选项。用 [`--dry-run`](../deployment/routing.zh-CN.md) 查看启动计划中的 `env`。

根据[启动器的合并规则](../../metainfer/env.py)，启动计划中的值优先于继承的环境，包括显式空字符串。

[dsv41-flash](../../models/deepseek/profiles/dsv41-flash.json) · [glm53](../../models/glm53/profiles/glm53.json) · [glm53-flash-fp8](../../models/glm53_flash/profiles/glm53-flash-fp8.json) · [glm53-flash-nvfp4](../../models/glm53_flash/profiles/glm53-flash-nvfp4.json) · [glm54-nvfp4](../../models/glm54/profiles/glm54-nvfp4.json) · [hy4](../../models/hy4/profiles/hy4.json) · [hy41-flash](../../models/hy41_flash/profiles/hy41-flash.json) · [step5](../../models/step5/profiles/step5.json)

## 启动与通用配置

| 变量 | 类型或单位 | 配方/角色与赋值 |
|---|---|---|
| `METAINFER_BUILD_METADATA_DIR` | 目录 | 未指定 |
| `METAINFER_BUILD_VARIANT` | 字符串 | 未指定 |
| `METAINFER_ENABLE_REQUEST_LIFECYCLE_LOG` | 开关 | 未指定 |
| `METAINFER_HY4_ROUTER` | 路由器名称 | 未指定 |
| `METAINFER_KV_ROW_BYTES` | 整数，字节/行 | 未指定 |
| `METAINFER_MODEL` | 配方标识 | 未指定 |
| `METAINFER_PARALLEL_PROMPT_ENCODE_IDS_ONLY` | 开关 | 未指定 |
| `METAINFER_PARALLEL_PROMPT_ENCODE_MAX_CHUNKS` | 整数，块数 | 未指定 |
| `METAINFER_REVISION` | 字符串 | 未指定 |
| `METAINFER_ROLE` | 进程角色 | 未指定 |
| `METAINFER_UNIBOOST_ALPHA_US_PER_TOKEN` | 浮点数，微秒/token | 未指定 |
| `METAINFER_USE_UNIFIED_RUNTIME` | 开关 | 未指定 |
| `METAINFER_VERSION` | 字符串 | 未指定 |

## 构建与源码回放

| 变量 | 类型或单位 | 配方/角色与赋值 |
|---|---|---|
| `METAINFER_DSV41_SOURCE_DIR` | 目录 | 未指定 |
| `METAINFER_FLASHINFER_SOURCE_DIR` | 目录 | 未指定 |
| `METAINFER_FLASH_FP8_SOURCE_DIR` | 目录 | 未指定 |
| `METAINFER_FLASH_NVFP4_SOURCE_DIR` | 目录 | 未指定 |
| `METAINFER_GLM54_SOURCE_DIR` | 目录 | 未指定 |
| `METAINFER_INT8_ALL_REDUCE_BUILD_DIR` | 目录 | 未指定 |
| `METAINFER_STEP5_ARCHIVE` | tar.gz 文件 | 未指定 |
| `METAINFER_STEP5_PREVIEW_SOURCE_DIR` | 目录 | 未指定 |

## 量化通信

同一通信组的各个 rank 应使用一致的站点和量化配置。站点行数阈值优先于通用阈值。[可选站点](../../patches/common/sglang/srt/distributed/device_communicators/quantized_collectives.py)包括 `cp_ag`、`cp_rs`、`dp_ag`、`dp_ag_partial`、`dp_rs`、`dp_slice`。

| 变量 | 类型或单位 | 配方/角色与赋值 |
|---|---|---|
| `METAINFER_ENABLE_INT8_ALL_REDUCE` | 开关 | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_INT8_ALL_REDUCE_ENABLE_SELF_TEST` | 开关 | `glm53/prefill` = `1`<br>`glm53/decode` = `1` |
| `METAINFER_INT8_ALL_REDUCE_ENABLE_TRACE` | 开关 | `glm53/prefill` = `0`<br>`glm53/decode` = `0` |
| `METAINFER_INT8_ALL_REDUCE_HIDDEN_SIZE` | 整数，隐藏维度 | 未指定 |
| `METAINFER_INT8_ALL_REDUCE_LIB_DIR` | 目录 | `glm53/prefill` = `/opt/meta-infer/lib/int8_all_reduce`<br>`glm53/decode` = `/opt/meta-infer/lib/int8_all_reduce` |
| `METAINFER_INT8_ALL_REDUCE_MAX_TOKENS` | 整数，token 数 | 未指定 |
| `METAINFER_INT8_ALL_REDUCE_MIN_MIB` | 整数，MiB | `glm53/prefill` = `16`<br>`glm53/decode` = `16` |
| `METAINFER_INT8_ALL_REDUCE_TRACE_ALL` | 字符串 | `glm53/prefill` = `0`<br>`glm53/decode` = `0` |
| `METAINFER_INT8_ALL_REDUCE_TRACE_MIN_BYTES` | 字符串 | `glm53/prefill` = `4194304`<br>`glm53/decode` = `4194304` |
| `METAINFER_INT8_ALL_REDUCE_VARIANT` | 实现名称 | 未指定 |
| `METAINFER_QUANT_COMM_CHECK_INTERVAL` | 整数，每 N 次非捕获调用检查一次，0 关闭 | `glm53/prefill` = `0` |
| `METAINFER_QUANT_COMM_DTYPE` | fp8 或 int8 | `hy4/prefill` = `fp8` |
| `METAINFER_QUANT_COMM_ENABLE_DRAFT` | 开关 | 未指定 |
| `METAINFER_QUANT_COMM_GROUP_SIZE` | 整数，2 的幂且至少为 16 | `hy4/prefill` = `128` |
| `METAINFER_QUANT_COMM_MIN_ROWS` | 整数，行数 | `glm53/prefill` = `1` |
| `METAINFER_QUANT_COMM_MIN_ROWS_CP_AG` | 整数，行数 | 未指定 |
| `METAINFER_QUANT_COMM_MIN_ROWS_CP_RS` | 整数，行数 | `glm53/prefill` = `1024`<br>`glm53/decode` = `0`<br>`hy4/prefill` = `896` |
| `METAINFER_QUANT_COMM_MIN_ROWS_DP_AG` | 整数，行数 | 未指定 |
| `METAINFER_QUANT_COMM_MIN_ROWS_DP_AG_PARTIAL` | 整数，行数 | 未指定 |
| `METAINFER_QUANT_COMM_MIN_ROWS_DP_RS` | 整数，行数 | 未指定 |
| `METAINFER_QUANT_COMM_MIN_ROWS_DP_SLICE` | 整数，行数 | 未指定 |
| `METAINFER_QUANT_COMM_PRESERVE_RESIDUAL` | 开关 | 未指定 |
| `METAINFER_QUANT_COMM_SITES` | off、all 或逗号分隔的站点 | `glm53/prefill` = `cp_ag,cp_rs`<br>`glm53/decode` = `off`<br>`hy4/prefill` = `cp_rs` |

## GLM-5.4

| 变量 | 类型或单位 | 配方/角色与赋值 |
|---|---|---|
| `METAINFER_GLM54_ALL_REDUCE_GROUP_SIZE` | 整数 | `glm54-nvfp4/prefill-0` = `64` |
| `METAINFER_GLM54_BOUNDARY_COLLECTIVE_MODE` | 模式 | `glm54-nvfp4/prefill-0` = `quarter` |
| `METAINFER_GLM54_BOUNDARY_VALIDATION_MODE` | 模式 | `glm54-nvfp4/prefill-0` = `first` |
| `METAINFER_GLM54_CODA_WAVE_MAX_ROWS` | 整数，行数 | `glm54-nvfp4/prefill-0` = `312` |
| `METAINFER_GLM54_CODA_WIDE_MAX_ROWS` | 整数，行数 | `glm54-nvfp4/prefill-0` = `156` |
| `METAINFER_GLM54_CP_KV_PACK_MODE` | 模式 | `glm54-nvfp4/prefill-1` = `check` |
| `METAINFER_GLM54_DCP_INT8_MIN_ROWS` | 整数，行数 | `glm54-nvfp4/decode` = `12` |
| `METAINFER_GLM54_DCP_REDUCE_MODE` | 模式 | `glm54-nvfp4/decode` = `check` |
| `METAINFER_GLM54_DECODE_CUTLASS_MODE` | 模式 | `glm54-nvfp4/decode` = `trace` |
| `METAINFER_GLM54_DECODE_INDEXER_MIN_ROWS` | 整数，行数 | `glm54-nvfp4/decode` = `32` |
| `METAINFER_GLM54_DECODE_INDEXER_MODE` | 模式 | `glm54-nvfp4/decode` = `both` |
| `METAINFER_GLM54_DECODE_SILU_FP8_MODE` | 模式 | `glm54-nvfp4/decode` = `check` |
| `METAINFER_GLM54_ENABLE_BOUNDARY_ALL_REDUCE` | 开关 | `glm54-nvfp4/prefill-0` = `1` |
| `METAINFER_GLM54_ENABLE_BOUNDARY_NORM` | 开关 | `glm54-nvfp4/prefill-0` = `1` |
| `METAINFER_GLM54_ENABLE_BOUNDARY_SPLIT` | 开关 | `glm54-nvfp4/prefill-0` = `1` |
| `METAINFER_GLM54_ENABLE_BOUNDED_SHORTEST_PREFILL` | 开关 | `glm54-nvfp4/prefill` = `1`<br>`glm54-nvfp4/decode` = `1` |
| `METAINFER_GLM54_ENABLE_DCP_HOST_CACHE` | 开关 | `glm54-nvfp4/prefill` = `1` |
| `METAINFER_GLM54_ENABLE_DEVICE_CALIBRATION` | 开关 | `glm54-nvfp4/prefill-0` = `1` |
| `METAINFER_GLM54_ENABLE_EAGER_SHARED_EXPERTS` | 开关 | `glm54-nvfp4/prefill` = `1` |
| `METAINFER_GLM54_ENABLE_LOCAL_ROUTING` | 开关 | `glm54-nvfp4/prefill-1` = `1` |
| `METAINFER_GLM54_ENABLE_LONG_CONTEXT_CALIBRATION` | 开关 | `glm54-nvfp4/prefill-0` = `1` |
| `METAINFER_GLM54_ENABLE_LOSSY_PEER_COPY` | 开关 | 未指定 |
| `METAINFER_GLM54_ENABLE_NVFP4_KV` | 开关 | `glm54-nvfp4/prefill` = `1`<br>`glm54-nvfp4/decode` = `1` |
| `METAINFER_GLM54_ENABLE_ONLINE_FP8_ATTENTION` | 开关 | `glm54-nvfp4/prefill` = `1`<br>`glm54-nvfp4/decode` = `1` |
| `METAINFER_GLM54_ENABLE_ONLINE_FP8_SHARED_EXPERTS` | 开关 | `glm54-nvfp4/prefill` = `1`<br>`glm54-nvfp4/decode` = `1` |
| `METAINFER_GLM54_ENABLE_PIPELINE_TIMING` | 开关 | `glm54-nvfp4/prefill` = `1` |
| `METAINFER_GLM54_ENABLE_REPLICA_CHECK` | 开关 | `glm54-nvfp4/decode` = `1` |
| `METAINFER_GLM54_ENABLE_TOPK_DELTA` | 开关 | `glm54-nvfp4/prefill-0` = `1` |
| `METAINFER_GLM54_GEMM_TILE16_STAGES` | 整数 | `glm54-nvfp4/decode` = `3` |
| `METAINFER_GLM54_GEMM_TILE8_STAGES` | 整数 | `glm54-nvfp4/decode` = `4` |
| `METAINFER_GLM54_INDEXER_SPLIT_MIN_ROWS` | 整数，行数 | `glm54-nvfp4/prefill-0` = `1024` |
| `METAINFER_GLM54_INDEXER_SPLIT_MIN_TOKENS` | 整数，token 数 | `glm54-nvfp4/prefill-0` = `32768` |
| `METAINFER_GLM54_KV_LOOKAHEAD_MODE` | 模式 | `glm54-nvfp4/prefill-1` = `first` |
| `METAINFER_GLM54_LOOP_ALL_GATHER_MODE` | 模式 | `glm54-nvfp4/prefill-1` = `dual` |
| `METAINFER_GLM54_LOOP_COLLECTIVE_MIN_ROWS` | 整数，行数 | `glm54-nvfp4/prefill-1` = `3072` |
| `METAINFER_GLM54_LOOP_REDUCE_SCATTER_MODE` | 模式 | `glm54-nvfp4/prefill-1` = `skew` |
| `METAINFER_GLM54_LOOP_VALIDATION_MODE` | 模式 | `glm54-nvfp4/prefill-1` = `first` |
| `METAINFER_GLM54_NVFP4_MOE_GROUP_MIN_ROWS` | 整数，行数 | `glm54-nvfp4/decode` = `20` |
| `METAINFER_GLM54_NVFP4_MOE_MAX_ROWS` | 整数，行数 | `glm54-nvfp4/decode` = `64` |
| `METAINFER_GLM54_NVFP4_MOE_MIN_ROWS` | 整数，行数 | `glm54-nvfp4/decode` = `2` |
| `METAINFER_GLM54_NVFP4_MOE_MODE` | 模式 | `glm54-nvfp4/decode` = `verified` |
| `METAINFER_GLM54_NVFP4_MOE_ROW_LIST` | 逗号分隔的行数 | 未指定 |
| `METAINFER_GLM54_NVFP4_MOE_VARIANT_MIN_ROWS` | 整数，行数 | `glm54-nvfp4/decode` = `20` |
| `METAINFER_GLM54_NVFP4_MOE_VARIANT_MODE` | 模式 | `glm54-nvfp4/decode` = `pairhint` |
| `METAINFER_GLM54_PEER_COPY_MIN_ROWS` | 整数，行数 | `glm54-nvfp4/prefill-0` = `3072` |
| `METAINFER_GLM54_PEER_COPY_MODE` | 模式 | `glm54-nvfp4/prefill-0` = `duo2` |
| `METAINFER_GLM54_PEER_COPY_VALIDATION_MODE` | 模式 | `glm54-nvfp4/prefill-0` = `first` |
| `METAINFER_GLM54_PIPELINE_ROUTE_MODE` | 模式 | `glm54-nvfp4/prefill` = `both` |
| `METAINFER_GLM54_PREFIX_REUSE_MIB` | 整数，MiB | `glm54-nvfp4/prefill-1` = `5760` |
| `METAINFER_GLM54_PRELUDE_WAVE_MAX_ROWS` | 整数，行数 | `glm54-nvfp4/prefill-0` = `152` |
| `METAINFER_GLM54_PRELUDE_WIDE_MAX_ROWS` | 整数，行数 | `glm54-nvfp4/prefill-0` = `308` |
| `METAINFER_GLM54_REDUCE_SCATTER_GROUP_SIZE` | 整数 | `glm54-nvfp4/prefill-1` = `64` |
| `METAINFER_GLM54_RETAIN_SUFFIX_MIN_PREFIX_TOKENS` | 整数，token 数 | `glm54-nvfp4/prefill` = `15360` |
| `METAINFER_GLM54_RUNTIME_DIR` | 目录 | 未指定 |
| `METAINFER_GLM54_SHARED_EXPERT_MAX_ROWS` | 整数，行数 | `glm54-nvfp4/prefill-0` = `6528`<br>`glm54-nvfp4/prefill-1` = `8192` |
| `METAINFER_GLM54_SHARED_EXPERT_MIN_ROWS` | 整数，行数 | `glm54-nvfp4/prefill` = `3072` |
| `METAINFER_GLM54_SHARED_EXPERT_OVERLAP_MODE` | 模式 | `glm54-nvfp4/prefill` = `event` |
| `METAINFER_GLM54_SPARSE_MLA_BLOCK_HEADS` | 整数 | `glm54-nvfp4/prefill-1` = `32` |
| `METAINFER_GLM54_SPARSE_MLA_CORRECTION` | 整数 | `glm54-nvfp4/prefill-0` = `0` |
| `METAINFER_GLM54_SPARSE_MLA_HEAD16_MODE` | 模式 | `glm54-nvfp4/prefill-0` = `check` |
| `METAINFER_GLM54_SPARSE_MLA_MAX_RELATIVE_ERROR` | 相对误差上限 | `glm54-nvfp4/prefill-0` = `0.045` |
| `METAINFER_GLM54_SPARSE_MLA_RESIDUAL_MODE` | 模式 | `glm54-nvfp4/prefill-0` = `sample` |
| `METAINFER_GLM54_SPARSE_MLA_TILE_CONFIG` | 头数、块大小、流水级数、warp 数 | `glm54-nvfp4/prefill-0` = `16,32,2,4` |
| `METAINFER_GLM54_TOPK_PACK_MODE` | 模式 | `glm54-nvfp4/prefill-0` = `check` |

## GLM-5.3

| 变量 | 类型或单位 | 配方/角色与赋值 |
|---|---|---|
| `METAINFER_GLM53_ATTN_TOPK_LIMIT` | 字符串 | `glm53/prefill` = `2048`<br>`glm53/decode` = `2048` |
| `METAINFER_GLM53_DCP_HANDOFF_DIR` | 目录 | 未指定 |
| `METAINFER_GLM53_DCP_HANDOFF_SHARDS` | 整数，分片数 | `glm53/prefill` = `8`<br>`glm53/decode` = `4` |
| `METAINFER_GLM53_DCP_MERGE_CHUNK_ROWS` | 整数，行数 | `glm53/decode` = `512` |
| `METAINFER_GLM53_DCP_VERIFY_INDEXER_ROWS_MODE` | off、check、on、audit 或 grouped | `glm53/decode` = `on` |
| `METAINFER_GLM53_DECODE_HIERARCHY_MAX_ROWS` | 整数，行数 | `glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_ATTN_ALL_REDUCE_SPLIT` | 开关 | `glm53/prefill` = `0`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_B12X_MOE_DECODE` | 开关 | `glm53/prefill` = `0`<br>`glm53/decode` = `1` |
| `METAINFER_GLM53_ENABLE_B12X_MOE_PREFILL` | 开关 | `glm53/prefill` = `1` |
| `METAINFER_GLM53_ENABLE_B12X_NVFP4_MICRO_KERNELS` | 开关 | `glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_CAPTURE_BARRIER` | 开关 | `glm53/prefill` = `0`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_CP_FP4_ALL_GATHER` | 开关 | `glm53/prefill` = `1` |
| `METAINFER_GLM53_ENABLE_CP_FP4_PCIE_REDUCE_SCATTER` | 开关 | `glm53/prefill` = `0`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_CP_FP4_REDUCE_SCATTER_QUANT` | 开关 | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_CP_FP4_SHARED_EXPERT_OVERLAP` | 开关 | `glm53/prefill` = `1` |
| `METAINFER_GLM53_ENABLE_CP_FP8_KV_ALL_GATHER` | 开关 | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_DCP_HANDOFF_OBSERVER` | 开关 | `glm53/prefill` = `0`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_DCP_PACK_PINNED_METADATA` | 开关 | `glm53/prefill` = `1` |
| `METAINFER_GLM53_ENABLE_DCP_PACK_TRANSFER_STREAM` | 开关 | `glm53/prefill` = `1` |
| `METAINFER_GLM53_ENABLE_DCP_PD` | 开关 | `glm53/decode` = `1` |
| `METAINFER_GLM53_ENABLE_DCP_WK_TINY_GEMM` | 开关 | `glm53/decode` = `1` |
| `METAINFER_GLM53_ENABLE_DIRECT_QUERY_PREPARATION` | 开关 | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_FUSED_INT8_ALL_REDUCE` | 开关 | `glm53/prefill` = `0` |
| `METAINFER_GLM53_ENABLE_FUSED_STRIDED_MQA` | 开关 | `glm53/prefill` = `1` |
| `METAINFER_GLM53_ENABLE_HISPARSE_COMPACT_INDEX_K` | 开关 | `glm53/decode` = `1` |
| `METAINFER_GLM53_ENABLE_INDEXER_BATCH_PLAN` | 开关 | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_INDEXER_WAVE_ROW_LIMIT` | 开关 | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_MOE_ALL_REDUCE_SIDE_STREAM` | 开关 | 未指定 |
| `METAINFER_GLM53_ENABLE_MOE_CHUNK_TIMING` | 开关 | 未指定 |
| `METAINFER_GLM53_ENABLE_PREFILL_ATTN_ONLINE_FP8` | 开关 | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_SHARED_EXPERT_ONLINE_FP8` | 开关 | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_SM120_DCP_ATTENTION` | 开关 | `glm53/decode` = `1` |
| `METAINFER_GLM53_ENABLE_SPARSE_MLA_PREFILL` | 开关 | `glm53/prefill` = `0`<br>`glm53/decode` = `1` |
| `METAINFER_GLM53_ENABLE_STATEFUL_ASSISTANT_STOP` | 开关 | `glm53/prefill` = `0`<br>`glm53/decode` = `1` |
| `METAINFER_GLM53_ENABLE_TOPK_PAGE_VIEW` | 开关 | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_ENABLE_TOPK_UNIT_METADATA` | 开关 | `glm53/prefill` = `1`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_FUSED_INT8_ALL_REDUCE_MAX_TOKENS` | 整数，token 数 | 未指定 |
| `METAINFER_GLM53_FUSED_STRIDED_MQA_BATCH_CONTROL_FILE` | 文件路径 | `glm53/prefill` = `/sgl-workspace/sglang/python/sglang/srt/layers/attention/dsa/fused_sm120/batched.enabled` |
| `METAINFER_GLM53_FUSED_STRIDED_MQA_CONTROL_FILE` | 文件路径 | 未指定 |
| `METAINFER_GLM53_INDEXER_CHUNK_ROWS` | 整数，行数 | `glm53/prefill` = `1024`<br>`glm53/decode` = `1024` |
| `METAINFER_GLM53_MOE_CHUNK_CONFIG_FILE` | 文件路径 | 未指定 |
| `METAINFER_GLM53_MOE_CHUNK_MIN_TOKENS` | 整数，token 数 | 未指定 |
| `METAINFER_GLM53_MOE_NUM_CHUNKS` | 整数，块数 | `glm53/prefill` = `0`<br>`glm53/decode` = `0` |
| `METAINFER_GLM53_SPARSE_MLA_PREFILL_BLOCK_N` | 整数 | 未指定 |
| `METAINFER_GLM53_SPARSE_MLA_PREFILL_NUM_STAGES` | 整数 | 未指定 |
| `METAINFER_GLM53_SPARSE_MLA_PREFILL_NUM_WARPS` | 整数 | 未指定 |

## GLM-5.3 Flash

| 变量 | 类型或单位 | 配方/角色与赋值 |
|---|---|---|
| `METAINFER_GLM_FLASH_B12X` | 开关 | `glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_CP4_WIRE6_MIN_GLOBAL_ROWS` | 整数，行数 | `glm53-flash-nvfp4/standalone` = `3840` |
| `METAINFER_GLM_FLASH_CP_FP8_ALL_GATHER_MIN_ROWS` | 整数，行数 | `glm53-flash-fp8/standalone` = `256`<br>`glm53-flash-nvfp4/standalone` = `256` |
| `METAINFER_GLM_FLASH_CP_FP8_ALL_GATHER_MODE` | 模式 | `glm53-flash-fp8/standalone` = `all`<br>`glm53-flash-nvfp4/standalone` = `all` |
| `METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_BLOCK_COLS` | 整数，列数 | `glm53-flash-fp8/standalone` = `1024`<br>`glm53-flash-nvfp4/standalone` = `1024` |
| `METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_MIN_ROWS` | 整数，行数 | `glm53-flash-fp8/standalone` = `256`<br>`glm53-flash-nvfp4/standalone` = `256` |
| `METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_MODE` | 模式 | `glm53-flash-fp8/standalone` = `all`<br>`glm53-flash-nvfp4/standalone` = `all` |
| `METAINFER_GLM_FLASH_CP_MOVE_LOG_DIR` | 目录 | 未指定 |
| `METAINFER_GLM_FLASH_CP_PERMUTATION_MODE` | 模式 | `glm53-flash-fp8/standalone` = `all`<br>`glm53-flash-nvfp4/standalone` = `all` |
| `METAINFER_GLM_FLASH_DRAFT_FP8` | 开关 | `glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_DRAFT_LAST_NVFP4` | 字符串 | `glm53-flash-nvfp4/standalone` = `on` |
| `METAINFER_GLM_FLASH_ENABLE_CP4_WIRE6` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_CP_CONCAT_ELISION` | 开关 | `glm53-flash-fp8/standalone` = `on`<br>`glm53-flash-nvfp4/standalone` = `on` |
| `METAINFER_GLM_FLASH_ENABLE_CP_FP4_ALL_GATHER` | 开关 | `glm53-flash-fp8/standalone` = `0`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_ENABLE_CP_MOVE` | 开关 | `glm53-flash-fp8/standalone` = `on`<br>`glm53-flash-nvfp4/standalone` = `on` |
| `METAINFER_GLM_FLASH_ENABLE_CP_MOVE_CHECK` | 开关 | `glm53-flash-fp8/standalone` = `0`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_ENABLE_DRAFT_COMPARISON` | 开关 | 未指定 |
| `METAINFER_GLM_FLASH_ENABLE_HOT_WHOLE_SUFFIX` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_KDA_FUSED_REDUCE_SCATTER` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_KDA_OWNER` | 开关 | `glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_ENABLE_KDA_PERSISTENT_WEIGHTS` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_LOW_M_TMA` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_MOE_FP8_PARTIALS` | 开关 | `glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_ALL_REDUCE` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_CALIBRATION` | 开关 | 未指定 |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_CP` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_CP_ALL_GATHER` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_CP_REDUCE_SCATTER` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_GATE` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_KV` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_LOGITS` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_SHARED_ADD` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_NVFP4_SPLIT_ADD` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_REDUCED_GREEDY_HEAD` | 开关 | `glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_ENABLE_SM12X_MOE` | 开关 | `glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_ENABLE_TP4_FUSED_MOE_ALL_SHAPES` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_ENABLE_TUNED_PCIE` | 开关 | `glm53-flash-fp8/standalone` = `1`<br>`glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_KDA_FP8_MIN_TOKENS` | 整数，token 数 | `glm53-flash-fp8/standalone` = `2048`<br>`glm53-flash-nvfp4/standalone` = `2048` |
| `METAINFER_GLM_FLASH_KDA_FP8_MODE` | 模式 | `glm53-flash-fp8/standalone` = `all`<br>`glm53-flash-nvfp4/standalone` = `all` |
| `METAINFER_GLM_FLASH_KDA_OWNER_CHECK_LIMIT` | 整数 | `glm53-flash-fp8/standalone` = `0`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_KDA_OWNER_CHECK_TRIGGER_FILE` | 文件路径 | `glm53-flash-nvfp4/standalone` = `/var/log/meta-infer/check-arm` |
| `METAINFER_GLM_FLASH_KDA_OWNER_LOG_DIR` | 目录 | `glm53-flash-fp8/standalone` = `/var/log/meta-infer/kda-owner`<br>`glm53-flash-nvfp4/standalone` = `/var/log/meta-infer/kda-owner` |
| `METAINFER_GLM_FLASH_KV_FP4` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_LOW_M_TMA_CHECK_LIMIT` | 整数 | `glm53-flash-nvfp4/standalone` = `84` |
| `METAINFER_GLM_FLASH_LOW_M_TMA_CHECK_TRIGGER_FILE` | 文件路径 | `glm53-flash-nvfp4/standalone` = `/var/log/meta-infer/lowm-check-arm` |
| `METAINFER_GLM_FLASH_LOW_M_TMA_LOG_DIR` | 目录 | `glm53-flash-nvfp4/standalone` = `/var/log/meta-infer/lowm-tma` |
| `METAINFER_GLM_FLASH_MOE_FP8_PARTIALS_MIN_TOKENS` | 整数，token 数 | `glm53-flash-fp8/standalone` = `2048`<br>`glm53-flash-nvfp4/standalone` = `2048` |
| `METAINFER_GLM_FLASH_NVFP4_ALL_REDUCE_MIN_ROWS` | 整数，行数 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_NVFP4_COMM_MODE` | 模式 | `glm53-flash-nvfp4/standalone` = `dynamic` |
| `METAINFER_GLM_FLASH_NVFP4_LIBRARY_PATH` | 文件路径 | 未指定 |
| `METAINFER_GLM_FLASH_PCIE_CONFIG_PATH` | 文件路径 | `glm53-flash-nvfp4/standalone` = `/opt/meta-infer/glm_flash/sm12x/pcie_complete_configs.json` |
| `METAINFER_GLM_FLASH_SM12X_LOG_DIR` | 目录 | `glm53-flash-fp8/standalone` = `/var/log/meta-infer/sm12x`<br>`glm53-flash-nvfp4/standalone` = `/var/log/meta-infer/sm12x` |
| `METAINFER_GLM_FLASH_TP4_DRAFT_NVFP4` | 开关 | `glm53-flash-nvfp4/standalone` = `1` |
| `METAINFER_GLM_FLASH_TP4_DRAFT_NVFP4_MAX_ROWS` | 整数，行数 | `glm53-flash-nvfp4/standalone` = `24` |
| `METAINFER_GLM_FLASH_WEIGHT_TMA_CHECK_LIMIT` | 整数 | `glm53-flash-fp8/standalone` = `0`<br>`glm53-flash-nvfp4/standalone` = `0` |
| `METAINFER_GLM_FLASH_WEIGHT_TMA_CHECK_TRIGGER_FILE` | 文件路径 | `glm53-flash-fp8/standalone` = `/var/log/meta-infer/weight-tma-armed`<br>`glm53-flash-nvfp4/standalone` = `/var/log/meta-infer/weight-tma-armed` |
| `METAINFER_GLM_FLASH_WEIGHT_TMA_LOG_DIR` | 目录 | `glm53-flash-fp8/standalone` = `/var/log/meta-infer/weight-tma`<br>`glm53-flash-nvfp4/standalone` = `/var/log/meta-infer/weight-tma` |

## HY4

| 变量 | 类型或单位 | 配方/角色与赋值 |
|---|---|---|
| `METAINFER_HY4_DCP_MLA32_TILE` | 逗号分隔的整数 | `hy4/decode` = `32,32,8,2,2` |
| `METAINFER_HY4_DECODE_B12X_MAX_ROWS` | 整数，行数 | `hy4/decode` = `154` |
| `METAINFER_HY4_DECODE_BACKFILL_LIMIT` | 整数，0–4 | `hy4/decode` = `2` |
| `METAINFER_HY4_DECODE_INDEX_ROW_SHARDING_MODE` | 模式，支持 shadow 和 enabled | `hy4/decode` = `enabled` |
| `METAINFER_HY4_ENABLE_B12X_INDEXER` | 开关 | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_BF16_SHARED_EXPERT_CP` | 开关 | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_DCP4_OPTIMIZATIONS` | 开关 | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_COMPACT_VERIFY_METADATA` | 开关 | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_DCP4` | 开关 | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_DECODE_RADIX_CACHE` | 开关 | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_DRAFT_HEAD_FP8` | 开关 | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_DRAFT_PACK_GATHER` | 开关 | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_FP8` | 开关 | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_PD` | 开关 | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_DFLY_TRITON` | 开关 | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_FLASHINFER_PREFILL` | 开关 | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_FUSED_SHARED_ACTIVATION_FP8` | 开关 | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_MOONCAKE_DCP_ARRAYS` | 开关 | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_NVFP4_BF16_DRAFT` | 开关 | `hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_NVFP4_MLA_KV` | 开关 | `hy4/prefill` = `1`<br>`hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_NVFP4_ROUTED_SCALE_CORRECTION` | 开关 | `hy4/prefill` = `1`<br>`hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_PACKED_CP` | 开关 | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_PP_EARLY_LAST_KV` | 开关 | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_PREFILL_FUSED_CP_UNPACK` | 开关 | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_PREFILL_FUSED_INDEXER` | 开关 | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_PREFILL_LOCAL_CP_GRAPH` | 开关 | `hy4/prefill` = `0` |
| `METAINFER_HY4_ENABLE_REPLICATED_PD_CP` | 开关 | `hy4/prefill` = `1`<br>`hy4/decode` = `1` |
| `METAINFER_HY4_ENABLE_STABLE_PP_CHUNK` | 开关 | `hy4/prefill` = `1` |
| `METAINFER_HY4_ENABLE_VISION_CP_ITEM_DP` | 开关 | `hy4/prefill` = `1` |
| `METAINFER_HY4_FLASH_DUMP_DIR` | 目录 | 未指定 |
| `METAINFER_HY4_IHC_DECODE_POLICY` | hpc、triton、mode 或 batch | `hy4/prefill` = `mode`<br>`hy4/decode` = `triton` |
| `METAINFER_HY4_IHC_LIB_PATH` | 文件路径 | `hy4/prefill` = `/opt/meta-infer/hy4-official/hpc_ihc_sm120.so`<br>`hy4/decode` = `/opt/meta-infer/hy4-official/hpc_ihc_sm120.so` |
| `METAINFER_HY4_IHC_PRE_MIN_TOKENS` | 整数，token 数 | 未指定 |
| `METAINFER_HY4_PREFILL_ALIGNMENT_CONTROL_FILE` | 文件路径 | `hy4/prefill` = `/hy4-align/control/arm` |
| `METAINFER_HY4_PREFILL_FUSED_INDEXER_CONTROL_FILE` | 文件路径 | `hy4/prefill` = `/opt/meta-infer/controls/hy4/fused_prefill_indexer.enabled` |

## HY4.1 Flash

| 变量 | 类型或单位 | 配方/角色与赋值 |
|---|---|---|
| `METAINFER_HY41_FLASH_CP_AUDIT` | 开关 | `hy41-flash/prefill` = `0`<br>`hy41-flash/decode` = `0` |
| `METAINFER_HY41_FLASH_CP_IHC` | 开关 | `hy41-flash/prefill` = `1` |
| `METAINFER_HY41_FLASH_DEFER_VERIFY` | 开关 | `hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_DUMP_DIR` | 目录 | 未指定 |
| `METAINFER_HY41_FLASH_ENABLE_PP2` | 开关 | `hy41-flash/prefill` = `1` |
| `METAINFER_HY41_FLASH_ENABLE_PREFILL_CP` | 开关 | `hy41-flash/prefill` = `1` |
| `METAINFER_HY41_FLASH_ENGRAM_IPC` | 开关 | `hy41-flash/prefill` = `0`<br>`hy41-flash/decode` = `0` |
| `METAINFER_HY41_FLASH_FP8_ALL_GATHER` | 开关 | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_FP8_ALL_REDUCE` | 开关 | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_FP8_INDEX` | 开关 | 未指定 |
| `METAINFER_HY41_FLASH_FP8_TRANSFER` | 开关 | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_FUSE_ADD` | 开关 | 未指定 |
| `METAINFER_HY41_FLASH_LATENT` | fp8 或 bf16 | 未指定 |
| `METAINFER_HY41_FLASH_NARROW_GEMM` | 开关 | 未指定 |
| `METAINFER_HY41_FLASH_NARROW_GEMM_W5` | 开关 | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_OUTPUT` | fp8 或 bf16 | 未指定 |
| `METAINFER_HY41_FLASH_PACK_KV` | 开关 | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_PD_AUDIT` | 开关 | `hy41-flash/decode` = `0` |
| `METAINFER_HY41_FLASH_PD_CP` | 开关 | `hy41-flash/prefill` = `1` |
| `METAINFER_HY41_FLASH_PD_DFLY` | 开关 | `hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_PICK` | 开关 | 未指定 |
| `METAINFER_HY41_FLASH_PROJECTION_DTYPE` | fp8 或 bf16 | `hy41-flash/prefill` = `fp8`<br>`hy41-flash/decode` = `fp8` |
| `METAINFER_HY41_FLASH_SHARED_EXPERT_W5` | 开关 | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_SM120_PREFILL` | 开关 | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_SMALL_FP8` | 开关 | 未指定 |
| `METAINFER_HY41_FLASH_TAIL_AUDIT` | 开关 | `hy41-flash/prefill` = `0`<br>`hy41-flash/decode` = `0` |
| `METAINFER_HY41_FLASH_TRANSFER_INDEX_TAIL` | 开关 | `hy41-flash/prefill` = `1`<br>`hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_WIDE_NARROW_GEMM_W5` | 开关 | `hy41-flash/decode` = `1` |
| `METAINFER_HY41_FLASH_WIDE_SHARED_EXPERT_W5` | 开关 | `hy41-flash/decode` = `1` |

## DeepSeek V4.1 Flash

| 变量 | 类型或单位 | 配方/角色与赋值 |
|---|---|---|
| `METAINFER_DSV41_BODY_ROWS` | 整数，行数 | 未指定 |
| `METAINFER_DSV41_BODY_SIZES` | 字符串 | 未指定 |
| `METAINFER_DSV41_CP_IRREGULAR` | 字符串 | 未指定 |
| `METAINFER_DSV41_CP_MXFP8_LOG_DIR` | 目录 | `dsv41-flash/standalone` = `/var/log/meta-infer/dsv41-cp` |
| `METAINFER_DSV41_CP_PIPELINE` | 字符串 | 未指定 |
| `METAINFER_DSV41_DENSE` | 字符串 | 未指定 |
| `METAINFER_DSV41_DENSE_TILES` | 字符串 | 未指定 |
| `METAINFER_DSV41_ENABLE_ADAPTIVE_PREFILL` | 开关 | 未指定 |
| `METAINFER_DSV41_ENABLE_CP_AG_QUANT` | 开关 | `dsv41-flash/standalone` = `0` |
| `METAINFER_DSV41_ENABLE_CP_AR_QUANT` | 开关 | `dsv41-flash/standalone` = `1` |
| `METAINFER_DSV41_ENABLE_CP_MXFP8` | 开关 | `dsv41-flash/standalone` = `1` |
| `METAINFER_DSV41_ENABLE_CP_MXFP8_AUDIT` | 开关 | 未指定 |
| `METAINFER_DSV41_ENABLE_CP_RS_QUANT` | 开关 | `dsv41-flash/standalone` = `1` |
| `METAINFER_DSV41_ENABLE_SHARED_EXPERT_OVERLAP` | 开关 | 未指定 |
| `METAINFER_DSV41_ENABLE_SHARED_OVERLAP` | 开关 | 未指定 |
| `METAINFER_DSV41_ENABLE_VISION_CP_DSPARK_REPLAY` | 开关 | `dsv41-flash/standalone` = `1` |
| `METAINFER_DSV41_HASH_HEADS` | 字符串 | 未指定 |
| `METAINFER_DSV41_HCMIX` | 字符串 | 未指定 |
| `METAINFER_DSV41_HC_OVERLAP` | 字符串 | 未指定 |
| `METAINFER_DSV41_INDEX` | 字符串 | 未指定 |
| `METAINFER_DSV41_LIVE` | 字符串 | 未指定 |
| `METAINFER_DSV41_MARKOV` | 字符串 | 未指定 |
| `METAINFER_DSV41_MOEGEMM` | 字符串 | 未指定 |
| `METAINFER_DSV41_PACK_VERIFY` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_ACTIVE` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_BURST` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_CHUNK` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_COALESCE` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_DELAY_MIN` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_ENGRAM` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_HC_VERIFY` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_LATE` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_LIMIT` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_LIVE` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_MIN_STEPS` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_MTILE` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_PACKED` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_PROJECT` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_QUANTUM` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_RADIX` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_ROWS` | 整数，行数 | 未指定 |
| `METAINFER_DSV41_POLICY_SLOPE` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_SPLIT_AFTER` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_TARGET` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_TERMINAL` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_THRESHOLD` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_VOCAB` | 字符串 | 未指定 |
| `METAINFER_DSV41_POLICY_WAVES` | 字符串 | 未指定 |
| `METAINFER_DSV41_PREFILL` | 字符串 | 未指定 |
| `METAINFER_DSV41_PREFILL_QUERY` | 字符串 | 未指定 |
| `METAINFER_DSV41_PREFILL_READ` | 字符串 | 未指定 |
| `METAINFER_DSV41_REDUCE` | 字符串 | 未指定 |
| `METAINFER_DSV41_ROUTES` | 字符串 | 未指定 |
| `METAINFER_DSV41_ROWS` | 整数，行数 | 未指定 |
| `METAINFER_DSV41_SEGMENT_MAX_BS` | 字符串 | 未指定 |
| `METAINFER_DSV41_TAIL_MAX_BS` | 字符串 | 未指定 |
| `METAINFER_DSV41_TARGET` | 字符串 | 未指定 |
| `METAINFER_DSV41_TARGET_TILE` | 字符串 | 未指定 |
| `METAINFER_DSV41_TOKEN_CACHE` | 字符串 | 未指定 |
| `METAINFER_DSV41_TRANSFER` | 字符串 | 未指定 |
| `METAINFER_DSV41_TRIM` | 字符串 | 未指定 |
| `METAINFER_DSV41_TRIM_PUBLICATION` | 字符串 | 未指定 |
| `METAINFER_DSV41_VERIFY_EARLY` | 字符串 | 未指定 |
| `METAINFER_DSV41_VERIFY_INDEX` | 字符串 | 未指定 |
| `METAINFER_DSV41_VOCAB` | 字符串 | 未指定 |

## Step5

| 变量 | 类型或单位 | 配方/角色与赋值 |
|---|---|---|
| `METAINFER_STEP5_CP_DEBUG_MODE` | 模式 | 未指定 |
| `METAINFER_STEP5_CP_MOE_TRANSPORT` | 模式 | `step5/prefill` = `nvfp4_direct` |
| `METAINFER_STEP5_ENABLE_CP_FUSED_REORDER` | 开关 | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_CP_KV_FP8` | 开关 | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_CP_PREFILL_BATCHED_SELECTION` | 开关 | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_CP_PREFILL_INDEX_OVERLAP` | 开关 | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_EXACT_CHAT_CHUNKS` | 开关 | 未指定 |
| `METAINFER_STEP5_ENABLE_EXPERT_BALANCING` | 开关 | `step5/decode` = `1` |
| `METAINFER_STEP5_ENABLE_FP8_DENSE_LINEAR` | 开关 | `step5/prefill` = `1`<br>`step5/decode` = `1` |
| `METAINFER_STEP5_ENABLE_HETEROGENEOUS_PD` | 开关 | `step5/prefill` = `1`<br>`step5/decode` = `1` |
| `METAINFER_STEP5_ENABLE_NVFP4_DECODE_SPLIT_KV` | 开关 | `step5/decode` = `1` |
| `METAINFER_STEP5_ENABLE_NVFP4_PREFILL_FP8` | 开关 | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_PP_EARLY_PROXY_SEND` | 开关 | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_PP_HOST_OUTPUT_REUSE` | 开关 | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_PP_HOST_OUTPUT_STREAM` | 开关 | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_PP_LOCAL_OUTPUT_ACK` | 开关 | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_PREFILL_SWA_BRANCH_RETENTION` | 开关 | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_SELECTION_PRECOMPILE` | 开关 | 未指定 |
| `METAINFER_STEP5_ENABLE_SM120_NVFP4_MOE_TUNING` | 开关 | `step5/decode` = `1` |
| `METAINFER_STEP5_ENABLE_SM120_PREFILL_FP4_LONG_QK` | 开关 | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_SM120_PREFILL_FP4_QK` | 开关 | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_SM120_PREFILL_VALUE_UNPACK` | 开关 | `step5/prefill` = `1` |
| `METAINFER_STEP5_ENABLE_SWA_FP8_DIRECT` | 开关 | `step5/decode` = `1` |
| `METAINFER_STEP5_ENABLE_SWA_KV_FP8` | 开关 | `step5/prefill` = `1`<br>`step5/decode` = `1` |
| `METAINFER_STEP5_ENABLE_TEXT_TOKEN_IDS` | 开关 | 未指定 |
| `METAINFER_STEP5_ENABLE_WIDE_SUFFIX_PROPOSALS` | 开关 | 未指定 |
| `METAINFER_STEP5_EXPERT_BALANCE_HOME_ONLY` | 开关 | 未指定 |
| `METAINFER_STEP5_FFN_GRAPH_CHECK_LEVEL` | 整数，检查级别 | 未指定 |
| `METAINFER_STEP5_PP_TRANSPORT` | 模式 | `step5/prefill` = `fp8` |
| `METAINFER_STEP5_PREFILL_FP8_LAYER_CACHE_LIMIT` | 整数，层数 | `step5/prefill` = `2` |
| `METAINFER_STEP5_STREAM_MOE_CONFIG_ID` | 整数 | `step5/decode` = `405` |
| `METAINFER_STEP5_WARP_MOE_CONFIG_ID` | 整数 | `step5/decode` = `102` |

## 上游组件与系统环境

这些键沿用所属组件的原名，具体行为取决于组件版本和运行环境。

| 变量 | 配方/角色与赋值 |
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

修改配方或注册表后，从仓库根目录运行 `python3 tools/check_naming.py --write` 更新双语参考。运行 `python3 tools/check_naming.py` 检查同步状态。
