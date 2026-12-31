# DeepSeek V4.1 Flash 单机八卡部署

[English](deepseek-v41-flash.md) · [简体中文](deepseek-v41-flash.zh-CN.md)

[文档导航](../README.zh-CN.md)

此配方支持在单台配有八张 SM120 GPU 的主机上进行文本推理。请在目标机器上检查参数解析、八卡数值精度、长上下文检索和端到端性能。对比时固定基线镜像，使用相同的权重和输入。

## 构建和模型选择

统一镜像内，DeepSeek 与 HY4、GLM-5.3 使用同一公开基座、SGLang 提交 `168f85b3` 和 FlashInfer 0.7.4。构建先在原始安装目录验证 DeepSeek 的补丁清单中的目标文件，只打包相对原生基座的改动。启动时在容器可写层选择文件。每个容器只运行一种模型，保留原生 DeepSeek 的 FlashInfer JIT 实现。请勿把容器内 SGLang 和 FlashInfer 目录以宿主机共享读写卷挂载。

[模型适配](../../models/deepseek/__init__.py)复制[模型配方](../../models/deepseek/profiles/dsv41-flash.json)，保持 TP8、PP1、CP8 interleave、EP4 和 DSPARK。每次验证五个草稿词元和一个锚点。新基座通过 `--engram-config '{"placement":"cpu"}'` 选择主机表，需预留主机内存。此部署的 attention DP 为 1，移除只适用于 attention DP 的 `--enable-dp-lm-head`。当前基座不支持旧版视觉回放参数，此配方的验证范围仅限文本推理。DeepSeek 包含不同缓存池，沿用上游布局，不强制指定 HY4 或 GLM 的 KV 行宽。

解码开启 `--enable-cp-decode-attn-tp` 时，查询投影 `wq_b` 沿输出维度切分，输出投影 `wo_b` 沿输入维度切分。FlashInfer 使用的 MXFP8 缩放表也要沿对应维度分片。[分片补丁](../../models/deepseek/patches/cp_decode_attn_tp.py.patch) 按 128 行、每行 4 个缩放字节的块切分，缓存解码分片并在返回预填充时恢复完整缩放表。该路径要求每个分片的权重行列均按 128 对齐，布局不符时会拒绝执行。可用[单卡诊断](../../tests/gpu/check_ds_scales.py)复核两种切分方向。

位置编码表使用与请求表相同的内部预留长度，供 DSPARK 在接近上下文上限时准备下一轮验证。请求可用的上下文长度和 YaRN 参数保持不变。

启用滑动窗口的有界重放后，预填充后段只处理各请求尾部。每个 CP 进程先选取并补齐自己的 token ID，再按与专家输入相同的进程顺序汇总。这样，专家路由使用的 ID 与打分行一一对应，包含尾部不足一个完整量化块、需要走上游计算路径的情况。

[补丁清单](../../models/deepseek/patches/manifest.json)绑定输入、补丁和输出摘要。旧版 `communicator_dsa_cp.py` 已不在新基座中。新路径由 `MoeRowTransport` 管理 CP 分片，由 CUDA 层边界负责合并共享和路由专家输出，并检查返回行数。

- 对满足条件的 128 行整块，先在本卡量化，按 rank 顺序收集 MXFP8 数据、缩放因子和路由结果。共享专家和路由专家复用同一份量化输入。路由门保持全局矩阵形状和行位置。草稿层及不足整块的输入保留原生路径，并记录原因。
- MoE 输出用每组 128 元素的 FP8 ReduceScatter，累加使用 FP32。大张量 AllReduce 先分片求和，再次量化后收集。小张量、布局不符合要求的张量和图捕获保留原生集合通信。未启用独立的 FP8 AllGather。量化通信有数值误差，必须与旧版和原生执行对照。
- 未知专家实现、错误并行配置和校验失败直接报错。通信中途失败不重试其他集合通信。日志分别检查 `DSV41 CP MXFP8 engaged`、`CP RS FP8 engaged`、`CP AR FP8 engaged`，未出现的优化须单独定位。

## 调度与验证

统一镜像使用最长前缀匹配、0.70 静态显存比例和 1/48 滑动窗口词元比例。在采用 TP8、CP8、EP4 的 SM120 上，DSpark 对每个批次大小只捕获一张执行完整候选过滤的验证图。这样可以启用分片索引，并为 32K 预填充保留 CUTLASS MoE 工作区。启动时用单词元请求预热。大块预填充之间可安排最多八次解码。默认关闭额外的入队等待，以降低短队列的首词元延迟。

在符合条件的 SM120 八卡节点上，预填充按层复用候选索引，使用 Engram 分片和分段 CUDA Graph。贪婪解码按词表分片选择候选，采样请求保留温度和概率校正逻辑。验证时同时覆盖两种请求，并检查缓存命中数和解码结果。

## 验证

从仓库根目录运行。第一步需要未修改的上游源码；不提供该目录时，补丁安装测试会跳过。

```bash
METAINFER_DSV41_SOURCE_DIR=/path/to/sglang/python/sglang \
  python3.12 -B -m unittest discover -s tests -p test_deepseek.py -v
METAINFER_USE_UNIFIED_RUNTIME=1 python3.12 -B -m metainfer --model dsv41-flash --trust-remote-code --dry-run
```

挂载经过审核的本地权重和模型代码，含随模型提供的 DSPARK 草稿或 `dspark/` 子目录。以下脚本的 `--trust-remote-code` 只用于可信权重。检查参数与导入不会加载完整权重。

```bash
export IMAGE=metainfer:single-p1
bash tools/build_public.sh --base
common=(--rm --init --network host --ipc host --gpus all --ulimit memlock=-1:-1
        --cap-add SYS_NICE --cap-add IPC_LOCK -v "${WEIGHTS:?}:/model:ro")
docker run "${common[@]}" --entrypoint /opt/sglang/bin/python3 \
  -v "$PWD/tools/deepseek_verify.py:/app/deepseek_verify.py:ro" \
  "${IMAGE:?}" /app/deepseek_verify.py --trust-remote-code
docker run "${common[@]}" "$IMAGE" --model dsv41-flash --trust-remote-code
```

默认服务位于 `127.0.0.1:30169`。正式验收应固定权重、输入和并行策略，先检查数学、代码、工具调用与长文检索，再检查 CP 尾块和前缀复用。对 128 行整块逐卡核对路由、缩放因子和专家输出，对量化通信单独记录误差。完成冷缓存和高前缀命中对照后，按场景报告首字延迟、逐词元延迟、吞吐、接受率与显存。
