# 本地 A/B 诊断

[English](README.md) · [简体中文](README.zh-CN.md)

服务端对照适合定位回归和复核前缀复用。客户端串行发送合成请求，不清理服务缓存，不控制其他流量。少量样本的中位数不能代表生产吞吐、并发能力或 SLO。从仓库根目录运行以下示例。

## 对比两次服务运行

先在隔离环境中启动[本机测试网关](../docs/deployment/serving.zh-CN.md)。客户端只接受带端口的 HTTP 回环地址，直连 `/v1/chat/completions`，不使用代理、凭据或重定向。将模型 ID 和端口改为实际值。使用 Python 3.10 以上版本，无需安装客户端依赖。

```bash
client=benchmarks/serving/diagnose.py
output=benchmarks/results/raw
args=(--profile hy4 --model hy4-experts-nvfp4 --url http://127.0.0.1:31675 --repeats 3)
python3 -B "$client" run "${args[@]}" --label baseline --output "$output/a"

# 将测试服务切换至候选版本，保持模型、硬件、路由和预热方式一致。
python3 -B "$client" run "${args[@]}" --label candidate --output "$output/b"
python3 -B "$client" compare "$output/a" "$output/b"
```

用 `--revision` 和 `--hardware` 记录实际服务的镜像 ID、GPU 型号及拓扑。默认[参数](configs/diagnostic.json)可由 `--config` 指定的 JSON 替代，命令行的 `--repeats`、`--records-per-side`、`--timeout-seconds` 和 `--max-tokens` 优先。默认超时为每次套接字操作 900 秒，生成上限为 Step5 的 2048 或其他配置的 512。

1. `control` 用短算术题确认可见答案为 42。此请求可能触发预热，单独统计。
2. 每轮 `fresh` 在[长文本](workloads/retrieval.json)开头加入新标识，要求检索取件码 73915。`reuse` 立即重用该前缀，只改问题编号。两次均检查答案及流式结束标志。默认三轮，共七次请求。
3. 两个名称只描述请求顺序。首个请求可能复用部分缓存，第二个也可能没有命中。服务端若报告 `usage.prompt_tokens_details.cached_tokens` 或 `usage.cached_tokens`，原值计入统计。缺失值为 `null`，实测零保留为零。记录条数与分词后的 token 数不同。
4. 默认每次生成新种子。要复用完全相同的请求，请对两组设置相同的 `--seed`，并先隔离两组缓存，防止上次运行影响结果。使用不同种子时请核对实际输入 token 数。

每次请求新建连接，从开始请求到收到首段非空白可见内容计为 `ttft_ms`，不计角色、推理字段或心跳为首个可见 token。`elapsed_ms` 计至收到最后一行响应体。两者均含客户端连接及传输时间。

## 保留与检查证据

输出目录必须是新目录。`metadata.json` 保存参数、工作负载、客户端摘要和种子。每次请求保留 `*.request.json`、响应体 `*.sse` 及对应各行的 `*.arrival_ms.json`。`samples.jsonl` 保存逐条结果和原始 usage。`summary.json` 记录各阶段有效样本数、每个指标的报告数和中位数。首次失败时保留现有数据并返回非零状态。

`compare` 检查样本与汇总的一致性，拒绝失败、未完成或请求配置不一致的运行。按阶段显示候选中位数减去基线中位数。任一侧无报告时差值为 `null`。硬件、服务版本和预热情况需结合元数据核对。

## 单独复核算子

以下包装脚本复用[已有 GPU 检查](../tests/gpu/run.sh)，将本地镜像标签解析为镜像 ID 后执行，输出原始日志和退出码。只在具备对应 GPU 和本地镜像的独立测试机上运行。

```bash
IMAGE=metainfer:all bash benchmarks/kernels/run.sh hy4 benchmarks/results/raw/kernel-hy4
IMAGE=metainfer:all bash benchmarks/kernels/run.sh int8-all-reduce benchmarks/results/raw/kernel-ar
```

`benchmarks/results/` 下的运行数据默认由 Git 忽略。分享前请检查日志和响应中的敏感内容。只验证客户端及脚本语法时，可离线运行以下命令。

```bash
python3 -B -m unittest discover -s tests -p test_benchmarks.py -v
```

比较前会按各自记录的种子重建请求，逐条重放 SSE 与到达时间，并检查样本顺序、答案、首段可见内容耗时、总耗时和已报告的缓存量。请保留完整的原始目录。缺失的缓存量仍为未知，未验证实际命中率的请求不能用于声称达到特定缓存条件。这些检查只验证记录间的一致性，无法证明数据来源。一个流式分块可能包含多个 token，不能据此计算逐 token 间隔。
