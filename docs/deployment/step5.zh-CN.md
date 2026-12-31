# Step5 双节点部署

[English](step5.md) · [简体中文](step5.zh-CN.md)

[文档导航](../README.zh-CN.md) · [角色配置](../../models/step5/profiles/step5.json) · [构建输入摘要](../../models/step5/files.json)

使用一台 8 卡 SM120 节点做 Prefill，另一台做 Decode。在任一节点使用同一个镜像再启动 CPU Router。

## 构建与隔离

```bash
bash tools/build_public.sh --all
docker run --rm metainfer:all --list-models
```

[构建程序](../../models/step5/build.py)以 SGLang v1.0.0 和共享的预填充与解码实现为基础，按[补丁清单](../../models/step5/source/patches.json)应用 Step5 改动。[固定版本的预览源码](https://github.com/sgl-project/sglang/tree/dfcafb2d952b6472d62626b13f94bc7c4b482841)仅补充缺失的文件。如果预览文件与基础引擎或共享实现中的文件同名，构建即停止。

[CUDA 构建阶段](../../models/step5/source/Dockerfile)编译七个动态库。预填充端的 `expert-location.json` 指定专家放置顺序，解码端的 `step5_placement.json` 决定 88 层 MoE 在 8 个 rank 间的专家副本分配。构建时逐项校验[产物清单](../../models/step5/files.json)中 195 个 Python 文件、7 个动态库和 2 份专家配置的 SHA-256，文件缺失或摘要不匹配即停止。

下文使用完整镜像。仅需基础配方和 Step5 时可用 `--step5` 构建，标签改为 `metainfer:with-step5`。每个角色使用独立容器，启动时只在该容器可写层应用差异。

## 启动计划

先审查权重中的代码，再显式传入 --trust-remote-code。两个示例使用文档地址，在对应节点改为实际地址、网卡和四个有序的 HCA 名称。

```bash
network=(--interface eth0 --ib mlx5_0,mlx5_1,mlx5_2,mlx5_3)
python3 -m metainfer --model step5 --role prefill --host 192.0.2.11 \
  "${network[@]}" --trust-remote-code --dry-run
python3 -m metainfer --model step5 --role decode --host 192.0.2.12 \
  "${network[@]}" --trust-remote-code --dry-run
```

在两台机器上分别设置 `WEIGHTS`、`ROLE` 和 `HOST`，按上例定义 `network`。`ROLE` 取 `prefill` 或 `decode`。先用 `--check` 验证导入和参数。正式启动时将 `--rm` 换为 `-d`，移除末尾的 `--check`，保留容器以便停机后检查日志。请在受限网络内运行。

```bash
docker run --rm --init --name "step5-${ROLE:?}" --gpus all --network host --ipc host --ulimit memlock=-1:-1 \
  --device /dev/infiniband --cap-add SYS_NICE \
  -v "${WEIGHTS:?}:/model:ro" metainfer:all \
  --model step5 --role "${ROLE:?}" --host "${HOST:?}" "${network[@]}" \
  --trust-remote-code --check
```

| 角色 | 并行方式 | GPU 0–7 对应的 HCA 序号 | 服务端口 |
|---|---|---|---|
| Prefill | TP4、PP2、EP4 | 0 1 2 3 0 1 2 3 | 29821 |
| Decode | TP8、PP1、EP8 | 0 0 1 1 2 2 3 3 | 29822 |

两端使用 29823 引导连接，页大小 64，EAGLE 草稿窗口 4。Prefill 在独立子进程中预编译候选筛选和 Top-K 内核，减少首批长请求触发编译的等待。对照测试可向容器传入 -e METAINFER_STEP5_ENABLE_SELECTION_PRECOMPILE=0。

## 启动 Router 并验证

等预填充端和解码端的 `/health` 都成功后，使用同一镜像连接两个地址。这里的 Router 只占用 CPU，默认监听回环地址。权重始终只读挂载在两端计算节点。

```bash
docker run -d --name step5-router --init --network host -e NVIDIA_VISIBLE_DEVICES=void \
  metainfer:all --model step5 --role router --host 127.0.0.1 \
  --prefill-host 192.0.2.11 --decode-host 192.0.2.12

curl -fsS http://127.0.0.1:29800/readyz
python3 tests/serving_probe.py --profile step5 --model step5 \
  --url http://127.0.0.1:29800 --output ./step5-check
```

启动检查和功能请求均不衡量稳定吞吐。默认 CP4 部署在接入并发流量前，可在 Router 所在机器执行以下命令，串行发送 12 个不同长度的请求，预热预填充 CUDA Graph。每个请求生成 4 个 token，脚本核对长度和结束原因。首次执行包含编译开销，请单独记录，不计入性能采样。

```bash
python3 models/step5/warmup.py --base-url http://127.0.0.1:29800
```

混合批次遇到尚未捕获的图时会回退到普通执行。单请求完成捕获后，并发请求可以复用对应的图。

## 流水线与解码容量

预填充端将 92 层分为 52 层和 40 层，异步批次深度为 1。处理完整的 9,856 个 token 分块时，四个 CP rank 各处理 2,464 行。满足形状和数据类型要求时，工作进程压缩路由数据，并将 Q6 归约分散通信与共享专家计算重叠。

解码端为 1 到 26 个并发序列捕获 CUDA 图。每个序列有 4 个验证位置，因此最大的验证批次包含 104 行。26 是解码端同时运行的请求数上限。端到端压测还包括排队和预填充中的请求。

## 长前缀复用

预填充端默认缓存两层的 FP8 转换结果。一个批次已有请求且剩余容量不超过分块长度的八分之一时，调度器将新请求留到下一批，以免为很短的片段处理另一份长页表。

异构部署中，解码端为整个滑动窗口重新分配空间并从预填充端接收新数据时，可以单独复用窗口之前的全注意力 KV 前缀。其他路径仍校验滑动窗口缓存。验证时可用同一长文档并发提出不同问题，同时检查答案、命中长度和预填充端的 `transfer_total`。仅看提示词命中数无法判断两端实际传输了多少数据。

## 排空请求与停机

按[分离式服务停机流程](serving.zh-CN.md#pd-shutdown)停止新流量，确认响应和 KV 传输完成后再依次停止入口和计算容器。

```bash
# 在运行入口的节点执行
docker stop --timeout 130 step5-router
# 分别在对应的计算节点执行
docker stop --timeout 130 step5-prefill
docker stop --timeout 130 step5-decode
```

默认预填充端有 4 个 HTTP 工作进程。父进程收齐排空确认后发送一次退出请求。8 个调度进程共享 60 秒的退出期限，依次释放按需捕获的前馈网络和投影 CUDA 图、主机缓存和通信资源，随后文本解码进程确认清理完成。检查各卡的 `Step5 prefill graphs released` 和父进程的 `Step5 schedulers joined`、`Step5 detokenizer cleanup confirmed` 和 `Step5 router closed`。

解码端各卡先释放主模型与草稿模型的 CUDA 图，再销毁通信组。核对 8 条 `Step5 decode graphs released` 和容器退出状态。出现 `Step5 shutdown incomplete` 或 `Schedulers still alive` 时保留完整日志，检查进程退出码和显存占用。
