# SM120 DSA 索引器的精确 top-k

[English](README.md) · [简体中文](README.zh-CN.md)

此实现面向 SM12x GPU，在不等长预填充和分页解码中计算 DeepSeek 稀疏注意力的索引得分和精确 top-k，支持 FP8 和 MXFP4。包内提供 `dsa_indexer_det_topk` 和 `dsa_indexer_det_topk_paged`。FlashInfer 的实验后端需要显式设置 `backend="sm120"`，自动选择不会启用此后端。内核在运行时编译。详见 [FlashInfer #7084](https://github.com/flashinfer-ai/flashinfer/issues/7084)。

## 接口约定

- 得分与 DeepGEMM 的 SM120 MQA logits 逐位一致。不等长输入对应 `fp8_mqa_logits` 和 `fp8_fp4_mqa_logits`，分页输入对应 `fp8_fp4_paged_mqa_logits`。
- 得分公式为 `s[t, j] = k_scale[j] * sum_h w[t, h] * relu(q[t, h] . k[j])`，其中 `w` 包含查询、softmax 和注意力头的全部缩放因子。
- 支持 32 或 64 个注意力头，头维度为 128，`1 <= top_k <= 4096`。
- 每行精确选出得分最高的 `min(top_k, visible)` 个键。同分时优先选择 ID 较大的键。不等长输入按 ID 升序返回，分页输入不保证顺序。未用槽位的索引为 `-1`，得分为 `-inf`。
- 调用不与主机同步，启动参数由形状决定。CUDA 图可重放捕获上限以内的所有长度。不等长调用的上限为 `max_seqlen_k` 或 `Tkv`，分页调用的上限为 `block_table.shape[1] * page_rows`。
- 持久化网格根据启动流上下文中的 SM 数量确定大小，支持绿色上下文和分区。

## 设计

### 预填充

短行按 16K、32K、48K 三档上限分组，每档启动一次常驻内核。每个 CTA 将一个查询块的得分写入 L2 临时缓冲区。负责筛选的 warp 同时处理上一块，通过直方图确定分界桶，列出桶内的键并写入位图。

长行先对均匀分布的键块精确打分，再按行估算阈值，目标是保留约 `2 * top_k` 个候选。扫描时收集超过阈值的键，随后对候选进行精确选择。候选数量超出允许范围的行需要重新精确扫描。

### 解码

1. 扫描内核将 logits 写入 L2 缓冲区。高分项通过 `evict_last` 在筛选前优先保留。超过 16K 个键的行还会生成按 FP16 分桶的直方图。
2. 不超过 16K 个键的行由单个 CTA 处理，整行保存在寄存器中，沿用 SGLang 的 DeepSeek-V4 寄存器 top-k 思路。长行由多个 CTA 根据直方图筛选，并按 ID 精确处理同分项。

长行筛选状态按轮次使用双缓冲，图重放无需重置。

## 上游内核测试

原始测试使用 RTX PRO 6000 Blackwell Server Edition（188 个 SM），清空 L2 后通过 CUPTI 计量内核耗时。所有即时编译内核均使用 CUDA 13.4。每个测试点选取以下实现中最快的一项作为基线。

- DeepGEMM logits（vLLM 固定版本 `a7a9277`）搭配 vLLM、SGLang 或 FlashInfer 的 top-k。
- DeepGEMM logits 搭配 GVR。
- b12x 融合索引器。

| 形式 | 测试范围 | 几何平均加速比 | 低于 0.99 倍的测试点 |
| --- | --- | --- | --- |
| 预填充，仅返回索引 | 152 个测试点，FP8 和 MXFP4，32 和 64 头，top-k 为 512 和 2048，覆盖新建、追加和混合片段 | 1.16 倍 | 无，最低 1.003 倍 |
| 解码 | 148 个测试点，批量 1–32，`next_n` 为 1、2、6，长度 1K–256K，FP8 和 MXFP4 | 1.05 倍 | 32 头、top-k 512、批量 32、`next_n` 为 2、长度 64K 时为 0.979 倍 |

该解码点的双行扫描比 DeepGEMM 慢约 1.5%，筛选比 GVR 慢约 2 微秒。对单进程测试中低于 0.99 倍的点分别启动新进程复测，其余点均达到或超过基线。

MXFP4 预填充扫描对 CUDA 工具链的指令调度敏感。在 64 头常驻路径上，与 CUDA 13.4 相比，13.0 快约 1%，12.9 慢约 8%，13.2 慢约 12%。RTX PRO 5500 配置（170 个 SM，112 MB L2）通过测试，抽查表现接近。

## 使用限制

- 同一设备上的并发流不能重叠执行分页调用。设备内共享 logits 和长行缓冲区。扩容时新缓冲区容量至少翻倍，旧缓冲区继续供先前捕获的 CUDA 图使用。logits 占用 `rows * block_table.shape[1] * page_rows * 4` 字节，长行状态每行约 113 KB。
- 在 CUDA 图捕获前先调用一次分页内核，确保长行状态已分配并清零。
- 如指定 `max_seqlen_k`，必须覆盖每个片段的键长度。超过上限的行不会写入结果。
- 测试覆盖 SM120（188 和 170 个 SM）及 SM121（GB10，48 个 SM）。分派阈值针对 SM120 的 128 MB L2 调优。在 GB10 的 24 MB L2 上，两种情况慢于采用 DeepGEMM logits 的基线。MXFP4、32 头、32K–40K 键的预填充最低为 0.68 倍，`next_n` 为 6 的解码为 0.967 倍。
