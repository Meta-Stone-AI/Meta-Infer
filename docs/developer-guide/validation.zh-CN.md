# 如何判断一套配置能否交付

[English](validation.md) · [简体中文](validation.zh-CN.md)

[文档导航](../README.zh-CN.md) · [部署命令](../deployment/serving.zh-CN.md) · [实现索引](../reference/optimizations.zh-CN.md)

按顺序检查。后一项依赖前一项，检查结果只适用于实际测过的范围。

| 检查 | 成功能说明什么 | 仍需验证 |
|---|---|---|
| CPU 单元测试 | 参数组合、补丁链、哈希、示例脚本与 llm-d 配置正确 | 基座及原生依赖兼容性 |
| Docker 构建 | 当前构建包含的目标文件通过摘要校验 | 设备、驱动与实际模块导入 |
| `--check` | 选中的 SGLang 或 Router 可以导入，参数解析器接受命令 | 模型配置读取、动态默认值、JIT、显存、RDMA 和端到端生成 |
| GPU 算子与权重抽样 | 指定的输入触发目标实现，可对比误差和耗时 | 所有层、所有输入和完整请求 |
| 完整集群回归 | 在指定拓扑和负载下，模型可以正确服务并满足相应指标 | 其他拓扑和负载需重新验证 |

## 1. CPU 和镜像

```bash
bash tests/cpu.sh
IMAGE=metainfer:all bash tests/all.sh
IMAGE=metainfer:all bash tests/smoke.sh
```

基础 CPU 测试会列出因缺少上游源码而跳过的用例。按[离线回放](../getting-started/dependencies.zh-CN.md)准备输入后，使用 `bash tests/cpu.sh --full` 要求全部执行。

[all.sh](../../tests/all.sh) 用独立容器逐个激活八套配方，并根据当前源码清单校验两套 GLM Flash 的发布目标和 Step5 的 204 项产物。Step5 还会执行真实的副本计划读取和布局计算，发现缺失文件、空洞或重复槽位时退出。它不挂载权重，不启动推理服务。脚本首先调用 [native.sh](../../tests/native.sh) 比较原生激活后与 base.lock 镜像中 SGLang 和 FlashInfer 两个包的文件内容与软链接，跳过 Python 字节码。确认两份镜像均已在本地。再按[启动示例](../deployment/routing.zh-CN.md)用相同的未适配权重对照普通响应和流式结束标志。

[smoke.sh](../../tests/smoke.sh) 在独立容器中顺序验证计算进程和 Router 的启动参数。使用文档保留地址并关闭容器网络，避免连接真实集群。请对完整镜像运行此脚本。三机和双机服务的真实请求见[服务验证](../deployment/serving.zh-CN.md)与 [Step5](../deployment/step5.zh-CN.md)。

## 2. GPU 微测

[运行脚本](../../tests/gpu/run.sh) 在单机、独立容器中使用真实发布算子和合成输入。需要支持 `--runtime nvidia` 的 Docker。请按机器上的空闲卡设置 `GPUS`，例如 `GPUS='"device=0,1,2,3"'`。默认选择与该项进程数相同数量的卡。每次只运行一项，检查最终输出。

```bash
export IMAGE=metainfer:all
bash tests/gpu/run.sh glm53
bash tests/gpu/run.sh int8-all-reduce
bash tests/gpu/run.sh hy4
bash tests/gpu/run.sh glm53-flash-fp8
bash tests/gpu/run.sh glm53-flash-nvfp4
bash tests/gpu/run.sh dsv41-scales
bash tests/gpu/run.sh dsv41-flash
bash tests/gpu/run.sh int6-vs-fp8
```

| 测试 | 使用的 GPU | 参照与读数 |
|---|---|---|
| INT8 AllReduce | 2 | 校验预编译扩展、六个变体的 PyBind 和 PyTorch 注册，逐个对照 FP32 归约，要求相对 L2 小于 0.02 |
| GLM | 1 | 相同 BF16 输入，比较 FP8 量化后拼接和 NVFP4 打包。读 `eager_wall`、重建误差和 RoPE 字节一致性。图模式只作诊断 |
| HY4 | 1 | 比较分开执行激活、量化和融合执行。验证量化编码及尺度逐位一致 |
| Flash FP8 / NVFP4 | 8 / 4 | 在相同输入上对比 NCCL BF16 ReduceScatter 与发布实现。校验实际交换的形状和字节数，避免把回退误判为命中 |
| DeepSeek 缩放表 | 1 | 两种投影各检查 8 个逻辑分片 |
| DeepSeek 通信 | 8 | 对比 BF16 与 CP 分组 FP8 归约。出现非预期实现回退时停止 |

[`dsv41-scales`](../../tests/gpu/check_ds_scales.py) 在一张 SM120 卡上依次模拟两个注意力投影各 8 个分片，比较 FlashInfer 重排后的字节、矩阵乘积、预填充恢复和 CUDA Graph 重放。该测试使用合成权重，八卡通信和完整模型需另外验证。

额外的 `int6-vs-fp8` 测试在同一份四卡 NVFP4 运行环境对比 BF16、FP8 和 INT6。它检查已安装分派函数的源码、闭包和常量，在内存副本中仅移除 INT6 的两个行数条件，触发同一实现的 FP8 回退。不会修改已安装的模块。默认 30 轮，每种执行顺序出现 5 次，分别记录对 BF16 的误差和相对 FP8 的耗时。遇到其他分派版本会拒绝运行。

在审核过 HY4 检查点的自定义代码后，可再运行下面的四卡检查。会读取指定层的真实投影权重、使用允许自定义代码的分词器，并测试模拟传输失败后的隔离行为。此检查不建立真实的跨机 RDMA 连接。

```bash
WEIGHTS=/path/to/Hy4-NVFP4 bash tests/gpu/run.sh hy4-weights
```

### 对比稀疏 MLA 实现

用一张 SM120 GPU 和 [base.lock](../../base.lock) 指定的镜像运行[稀疏 MLA 检查](../../tests/gpu/sparse_mla_prefill.py)。将 `BASELINE` 设为对照版本的仓库绝对路径。两个版本都需要提供 `models/glm53/patches/sglang/kernels/ops/attention/sparse_mla_prefill_sm120.py` 中的分页和张量接口。两个目录均以只读方式挂载，无需权重。

```bash
export BASELINE=/path/to/previous-checkout
docker run --rm --network none --gpus 1 \
  -v "$PWD:/candidate:ro" -v "$BASELINE:/baseline:ro" \
  --entrypoint /opt/sglang/bin/python3 "$(cat base.lock)" \
  -B /candidate/tests/gpu/sparse_mla_prefill.py --baseline /baseline
```

分页接口与张量接口各检查四组输入，覆盖常量、随机值和变长索引。每版应有 8 次命中、4 次预期回退，两个版本的输出应逐位一致。只验证当前实现时，去掉旧版目录挂载与 `--baseline /baseline`。该测试使用 656 字节的输入行，432 和 464 字节的 KV 写入另见[缓存写入检查](extensions.zh-CN.md)。

## 3. 加载权重和验证服务

1. 按[部署命令](../deployment/serving.zh-CN.md)准备独占的 GPU、主机内存和 RDMA。记录镜像 ID、驱动、权重哈希、每个容器的 `--dry-run` 与实际服务日志。核对分片、分层、可用 KV 槽和是否有回退。
2. 先测 `/health`、模型列表、短请求与流式响应，再测多轮、长上下文检索、输出终止和 token 计数。双 TP4 分开验证两个端口。P/D 先分别检查两端，再经入口验证同一请求能完成 KV 交接。
3. 在无业务流量的独立服务上按需预热。HY4 依次发出两条长提示词，检查编译后新前缀的结果。**DeepSeek 脚本会调用清空 KV 的接口**，不要对正在服务的实例运行。

```bash
python3 tools/warmup_hy4.py --base-url http://127.0.0.1:31675
python3 tools/warmup_deepseek.py --url http://127.0.0.1:30169
```

验证 [GLM-5.4 NVFP4](../deployment/serving.zh-CN.md#glm54) 时，收集两台预填充主机与解码端的日志。核对三段是否分别使用 4、8、4 张卡，循环段是否执行两次，NVFP4 KV 传输和预填充主机缓存分配是否正常。对比首次请求与复用同一前缀的请求。测吞吐前先检查长输入检索和输出质量。保留 GLM-5.3 原配置复测，并在独立容器中核对原生依赖路径。

## 4. 对比性能

固定权重、硬件、版本、输入输出长度与并发，区分冷 KV、热 KV 和首次编译。先与同基座、仅关闭目标优化的配置做多轮交替对照，留存实际命中计数和质量差异。再用原版 SGLang 做独立整机对照。若原版无法支持相同拓扑，应明确记录限制。

至少分列首 token 延迟、后续每 token 延迟、输出吞吐、错误率、缓存命中和目标时延下的最高达标并发。报告中位数和尾延迟，保留失败档。核对精度与端到端服务后，才能把算子收益用于生产配置选择。

## GLM-5.3 和 HY4 的 Prometheus 检查

两套配方在启用指标时通过独立的 Python 进程渲染 `/metrics`，避免 HTTP 事件循环直接遍历多进程指标。辅助进程按需启动。它和服务进程需要使用同一个可读的 Prometheus 多进程目录。进程数、管道和内存限额需为它留出空间。渲染失败时检查 HTTP 503 和服务日志。先核查连接断开、辅助进程退出、重启和关停，再用真实流量比较有无采集时的流式延迟。

以下检查在本次源码构建的统一镜像内执行，不需要权重或 GPU。每个模型都使用独立的临时容器。使用预先核对的镜像 ID。

```bash
set -eu
for model in glm53 hy4; do
  docker run --rm --pull never --network none --runtime runc \
    -v "$PWD/tests/metrics:/checks:ro" --entrypoint bash "${IMAGE:?}" -ec '
      cd /app
      /usr/bin/python3 -B -c "import sys; from metainfer.__main__ import activate; activate(sys.argv[1])" "$1"
      export METAINFER_MODEL="$1" METAINFER_ROLE=decode PYTHONPATH=/app:/sgl-workspace/sglang/python
      case "$1" in
        glm53) export METAINFER_KV_ROW_BYTES=464 ;;
        hy4) export METAINFER_KV_ROW_BYTES=432 ;;
      esac
      cd /checks
      python3 -B check_disconnect.py
      python3 -B -m pytest -p no:cacheprovider -q check_prometheus.py
    ' _ "$model"
done
```

测试覆盖响应内容、断连、超时和回收。它不测量模型生成延迟或吞吐量。
