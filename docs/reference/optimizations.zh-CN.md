# 从启动参数追到算子

[English](optimizations.md) · [简体中文](optimizations.zh-CN.md)

[文档导航](../README.zh-CN.md) · [构建要求](../getting-started/build.zh-CN.md) · [验证方法](../developer-guide/validation.zh-CN.md)

先从 [模型包内的 profiles](../../models/README.zh-CN.md) 找到角色对应的 `options` 和 `env`，用 `--dry-run` 检查[启动计划](../../metainfer/plan.py)，再沿下表查找该镜像实际使用的代码。每次修改都要保留分派条件和回退路径。配置开启某项能力后，还要用相应输入验证具体实现是否命中。

| 统一镜像中的配方 | 构建与激活 | 如何核对 |
|---|---|---|
| `hy4`、`glm53` | [共享清单](../../patches/common/manifest.json)、[HY4 清单](../../models/hy4/patches/manifest.json)、[GLM-5.3 清单](../../models/glm53/patches/manifest.json)和[算子链接](../../patches/operators.json)由[安装脚本](../../tools/install_single.py)组装成 P/D 文件集 | [激活与原生隔离测试](../../tests/test_native_build.py)、[KV 写入](../../tests/gpu/kv_writer.py) |
| `glm54-nvfp4` | [完整镜像构建阶段](../../docker/Dockerfile.full)按 [GLM-5.4 输入清单](../../models/glm54/inputs.lock)单独打包该模型的运行时和 Router。 | [三机部署与检查](../deployment/serving.zh-CN.md#glm54) |
| `hy41-flash` | [打包程序](../../tools/bundle_variant.py)根据[独立清单](../../models/hy41_flash/patches/manifest.json)在 SGLang v1.0.0 基座上生成模型专属补丁。 | [单机部署与检查](../deployment/serving.zh-CN.md#hy41-flash) |
| `dsv41-flash` | [独立补丁清单](../../models/deepseek/patches/manifest.json)由[DeepSeek 安装脚本](../../tools/deepseek_install.py)应用到原始基座 | [配置与补丁测试](../../tests/test_deepseek.py)、[通信微测](../../tests/gpu/bench_ds.py) |
| `step5` | [预览源码与补丁](../../models/step5/source/patches.json)经[构建](../../models/step5/build.py)和[差异打包](../../models/step5/bundle.py)后由独立运行时激活 | [源码回放](../../tests/test_step5_source.py)、[双机验证](../deployment/step5.zh-CN.md) |
| `glm53-flash-fp8`、`glm53-flash-nvfp4` | [构建流程](../../docker/Dockerfile.full)先生成 FP8，再派生 NVFP4。[打包程序](../../tools/bundle_flash.py)分别保存两者相对共享基座的差异，启动时按配方校验并应用 | [源码与目录校验](glm53-flash.zh-CN.md)、[通信微测](../../tests/gpu/bench_flash.py) |

在补丁清单中，`overlay` 表示完整文件，`patch` 表示相对于前一步的差异。核对最后一步的输出摘要和[实际激活路径](../../metainfer/overlay.py)。历史清单保留了对应版本文件名，复现早期镜像时参阅五运行时构建。

## 共用思路

长输入的预填充阶段按序列分片（CP），降低每卡计算和缓存压力。激活跨卡前先量化，必要时把专家路由和尺度一起传输。分片求和（ReduceScatter）把结果直接留在负责后续计算的卡上。量化和解包本身也有成本，小批次和不满足布局约束的输入会回退。

解码阶段按模型对键值缓存（KV）分片、压缩或复用。投机解码先生成若干草稿 token，再由目标模型验证。验证能否摊薄开销取决于接受长度和批量。SGLang 提供并行、投机、图回放和缓存机制，下面列出具体接入、数据布局和分派差异。

## GLM-5.3 NVFP4

[启动参数](../../models/glm53/profiles/glm53.json) · [模型专用补丁](../../models/glm53/patches) · [KV 微测](../../tests/gpu/bench_glm.py)

- **长输入与交接**。两台预填充节点使用 TP4、PP4 和交错 CP4。`SGLANG_PP_LAYER_PARTITION=18,21,21,18` 指定四段分层。分片按约定交给 Mooncake，解码使用 TP8 和 DCP4。两端必须采用同一 KV 格式。
- [预填充通信](../../models/glm53/patches/sglang/srt/distributed/device_communicators/prefill_int8_all_reduce.py)检查通信组、张量形状、地址对齐和图捕获状态。只有满足条件的输入才会进入 [INT8 AllReduce](../../kernels/communication/int8_all_reduce.py)。
- **存储**。[打包内核](../../kernels/kv_cache/glm_fp4_cache.py)将 512 维潜向量编码为 256 字节，附 80 字节尺度和 128 字节 BF16 位置分量。每行从 656 减到 464 字节。索引池另算，重建误差需单独检查。
- **索引**。[预填充融合索引器](../../kernels/attention/fused_sm120)按请求边界筛选候选，减少完整打分矩阵写回。[解码验证](../../models/glm53/patches/sglang/srt/layers/attention/dsa/dcp_verify_indexer_rows.py)对符合条件的 8–12 请求、每请求 4 行验证按卡分摊，再映射到本地页。
- [稀疏 MLA 预填充](../../models/glm53/patches/sglang/kernels/ops/attention/sparse_mla_prefill_sm120.py)由[注意力适配器](../../models/glm53/patches/sglang/kernels/ops/attention/flash_mla_sm120.py.patch)分派。用[算子检查](../../tests/gpu/sparse_mla_prefill.py)分别覆盖 `sparse_mla_prefill` 的命中与回退。
- **小批次**。解码端 1–16 行且满足布局约束时选择 B12x，更大批量回退。窗口 12 是并行运行请求数上限，每卡主 KV 池上限 466,944 槽。预填充的 TP4、EP4 不满足解码侧的 TP8、EP1 条件。

## GLM-5.4 NVFP4

对照[配方](../../models/glm54/profiles/glm54-nvfp4.json)和[三机分工](../deployment/serving.zh-CN.md#glm54)。[启动计划](../../models/glm54/plan.py)按预填充主机分别应用 `rank_env`，从 `/runtimes/glm54-nvfp4` 下选择 `boundary`（首尾段）、`loop`（循环段）或 `decode`（解码）目录。用 `--pp-stage-tp-sizes` 和 `--pp-stage-cp-sizes` 查看各段的张量并行度与上下文并行度。首尾段在段间交接时保留完整序列。循环段把查询行分给八张卡，同一组 28 层执行两次。

- **[索引](../../models/glm54/patches/src/boundary/sglang/srt/layers/attention/dsa/dsa_indexer.py.patch)。** 长查询满足条件时，首尾段将索引计算分给四张卡，即使行数无法均分也能切分。汇集时补齐的行会在注意力计算前裁掉。分别用行数对齐和不对齐的分块核对索引顺序，并确认所有进程参与同一轮集合通信。
- **[稀疏注意力](../../models/glm54/patches/src/boundary/metainfer_glm54/sparse_mla_residual.py)。** 对符合条件的大批次，预填充端用动态 FP8 完成部分计算，旋转位置部分保留 BF16。按行抽样与 BF16 结果比较，抽样相对范数误差超过 0.045 时用 BF16 重算本次调用。应分别检查回退路径和端到端回答质量。
- **[KV 复用](../../models/glm54/patches/src/loop/metainfer_glm54/kv_lookahead.py)。** 在每卡 5,760 MiB 的显存预算内，循环段第二次执行时复用已还原的 BF16 前缀。复用未覆盖的层可在通信期间提前读取并反量化下一层的 NVFP4 历史缓存。对比冷启动和重复前缀时，先排查是否正在从主机内存恢复缓存。
- **[解码](../../models/glm54/patches/src/decode/metainfer_glm54/nvfp4_moe.py)。** 八张卡分担权重，每四张卡按 token 分片存储 KV。输入为 2 至 64 行且满足其他条件时，先对照 FlashInfer 核验候选结果，再启用 [NVFP4 专家内核](../../models/glm54/patches/src/decode/metainfer_glm54/nvfp4_moe.cu)。从 20 行起采用分组版本。推测验证时一个请求可产生多行，分析性能时按算子的输入行数分组。

## HY4 NVFP4

[启动参数](../../models/hy4/profiles/hy4.json) · [模型专用补丁](../../models/hy4/patches) · [激活量化微测](../../tests/gpu/bench_hy4_activation.py)

- **预填充**。[专家输入打包](../../models/hy4/patches/sglang/srt/models/hy4_nvfp4_packed_cp.py)合并 NVFP4 激活、尺度、路由权重和专家编号，允许通信与共享专家计算重叠。宽度 6,144 时每行载荷 3,520 字节。共享专家使用 [融合激活与量化](../../kernels/quantization/silu_fp8.py)中的 `silu_and_mul_quantize_fp8`，减少中间写回。
- **归约**。CP4 每卡至少输出 896 行才尝试 FP8 归约。`/hy4-align/control/arm` 的 `all` 只选择输出投影、共享专家和 CP 归约，不能将实验开关全部计为已生效。分词器、长输入索引和多图负载均有条件分派。
- **解码**。CLI 沿用 `fp8_e4m3`，由 [HY4 KV 实现](../../kernels/kv_cache/hy4_nvfp4_kv.py)通过 `METAINFER_HY4_ENABLE_NVFP4_MLA_KV=1` 切换为 432 字节布局。DFLY 块宽 4（每步 3 个草稿），解码图覆盖至 32。DCP4 配方调整稀疏 MLA 分块、融合兼容的注意力 sink，并对指定查询规模启用 PCIe IPC。预填充控制文件使用 `all-gate` 时启用 FP8 注意力门控，使用 `all` 时关闭。大请求等待预分配时，[有界回填](../../patches/common/sglang/srt/disaggregation/decode.py.patch)最多允许两个后续请求先行。

## HY4.1 Flash NVFP4

[角色配方](../../models/hy41_flash/profiles/hy41-flash.json) · [启动计划](../../models/hy41_flash/plan.py) · [单机示例](../../examples/hy41_flash.sh)

- `RadixArk/Hy4.1-flash-NVFP4` 的路由专家采用 NVFP4，Engram 嵌入表、稠密 MLP 和共享专家使用 BF16。
- 预填充使用 TP2、PP2、CP2 和 EP2，解码使用 TP4。两端在同一台主机上各使用四张 SM120 GPU。
- DFly 2.1 的原始配置为 `dfly_block_size=8`。解码配方用 `--speculative-dfly-block-size 5` 将验证窗口设为 1 个锚点和 4 个草稿 token。
- 两端使用 FP8 E4M3 KV 缓存，页大小为 64 个 token。按容器内的本地 rank 核对两块 HCA 的顺序。预填充按 0、1、0、1 分配，解码按 0、0、1、1 分配。

## GLM-5.3 Flash FP8

[启动参数](../../models/glm53_flash/profiles/glm53-flash-fp8.json) · [12 个目标文件](../../models/glm53_flash/optimizations/glm53-flash-fp8.json)

- **预填充**。基座支持 CP8、FP8 归约和按行数量化。完整分块为 16,384 token。[KDA 投影](../../models/glm53_flash/optimizations/src/glm53_flash_fp8/frozen/kda_owner_ops.py)将窄输入交换到负责输出的卡，复用量化权重，避免重复归约。需要额外的权重缓存。
- **专家计算**。[TMA 路径](../../models/glm53_flash/optimizations/src/glm53_flash_fp8/frozen/fused_moe.py)只对匹配的大块 FP8 下投影搬运权重。目标 MoE 在符合形状的 1–64 行上使用 [W4A4](../../models/glm53_flash/optimizations/src/glm53_flash_fp8/frozen/sm12x_moe_op.py)。大块预填充和草稿保留 FP8。
- **上下文**。HiCache 比例 2，KV 上限 1,114,112 token，Mamba 状态池 83 槽。运行上限还受状态池、图和可用内存限制。

## GLM-5.3 Flash NVFP4

[启动参数](../../models/glm53_flash/profiles/glm53-flash-nvfp4.json) · [31 个目标文件](../../models/glm53_flash/optimizations/glm53-flash-nvfp4.json)

- **长上下文**。`METAINFER_GLM_FLASH_KV_FP4=1` 让 [TileLang 读取路径](../../models/glm53_flash/optimizations/src/glm53_flash_nvfp4/tp4_c)解包 256 字节数据与 64 字节尺度。该布局限定无旋转位置分量的对应模型和 DCP1。
- **通信**。[INT6 分派](../../models/glm53_flash/optimizations/src/glm53_flash_nvfp4/tp4_c/0001-ops.patch)在四卡 4,096 维 BF16 路径中，覆盖 AllGather 本地 1,668 或 2,048 行、ReduceScatter 全局 6,672 或 8,192 行。每行含尺度 3,328 字节，其他形状保留原分派。
- **草稿**。EAGLE 使用 NVFP4 草稿专家缓存。图预热构建缓存，目标模型旧版 B12x 路径与草稿 FP8 均关闭。更新草稿权重需重启。两副本独立承载会话，不能把两者的容量加到同一个请求上。

## DeepSeek V4.1 Flash

[启动参数](../../models/deepseek/profiles/dsv41-flash.json) · [当前基座的 7 个目标文件](../../models/deepseek/patches/manifest.json) · [迁移说明](deepseek-v41-flash.zh-CN.md)

- **专家输入**。[MXFP8](../../models/deepseek/patches/moe_transport.py.patch)在本地量化后交换，复用路由和共享专家输入。路由仍用 BF16。主模型要求 CP8、EP4、宽度 5,120 和满足对齐要求的预填充行数。
- **归约**。[FP8 实现](../../models/deepseek/patches)按 128 个通道分组交换和求和。大张量 AllReduce 也使用量化，独立 AllGather 量化关闭。两次量化的路径需单独检查误差。
- **调度**。[自适应预填充](../../models/deepseek/patches/scheduler.py.patch)在长预填充后保留最多八步解码。少量长请求排队时，最多额外等待十二步。空闲时立即接收请求。
- **解码**。[统一配方](../../models/deepseek/__init__.py)使用 DSPARK，块宽 5，连同锚点形成六个词元的验证窗口。

## Step5 NVFP4

[启动参数](../../models/step5/profiles/step5.json) · [角色适配](../../models/step5/plan.py) · [产物清单](../../models/step5/files.json)

- 预填充采用 TP4、CP4 和 PP2，两级流水线分别运行 52 和 40 层。解码使用 TP8，最多同时运行 26 个请求。[角色适配器](../../models/step5/plan.py)按角色为八张卡映射四个 RDMA 设备。检查两端的设备顺序和 KV 交接。
- 启动前检查两端的专家放置和预编译。使用[双机部署步骤](../deployment/step5.zh-CN.md)通过 Router 验证普通请求和流式请求，避免将参数检查当作服务可用的证据。

## 修改原则

参数变动先验证 `--dry-run`，保留角色边界。修改内核时从清单定位真实起点，在独立环境验证每一步摘要、布局与数值，再比较耗时。不要对 `models/*/optimizations/src` 和 `patches/common/optimizations` 执行全目录格式化。预填充吞吐、首字延迟、单 token 延迟和长期并发需分别测量，载荷减少比例只表示数据布局的变化。
