# 按模型启动

[English](serving.md) · [简体中文](serving.zh-CN.md)

[文档导航](../README.zh-CN.md) · [配置目录](../../models/README.zh-CN.md) · [检查与预热](../developer-guide/validation.zh-CN.md)

[![自动匹配、单机服务和预填充与解码分离部署](../assets/deployment-zh.svg)](../assets/deployment-zh.svg)

[English diagram](../assets/deployment-en.svg) · [模型匹配与原生回退](routing.zh-CN.md)

Step5 请使用[独立的双节点配置](step5.zh-CN.md)。以下命令使用 Bash，IMAGE 需设为包含所选模型的本地镜像。先在对应节点设置 `WEIGHTS` 为匹配模型的本地绝对路径，目录需含 `config.json`、分词器和完整权重。每个示例独立运行，单机命令会占用指定 GPU。使用 `--dry-run` 可先预览；使用 `--check` 只检查引擎与参数。

```bash
IMAGE=${IMAGE:-metainfer:all}
test -s "${WEIGHTS:?}/config.json"
common=(--rm --init --network host --ipc host --ulimit memlock=-1:-1
        -v "$WEIGHTS:/model:ro")
```

示例假设可信的 Linux 专用节点，已安装 NVIDIA 容器运行环境。宿主网络和 IPC 由进程共享。只向受信网络开放所需接口，入口另行配置认证。NUMA 示例请用 `nvidia-smi topo -m` 和 `lscpu` 核对，保证容器可访问指定 CPU 和内存节点。独立服务默认仅监听 `127.0.0.1`，可加 `--host` 和 `--port`。容器内权重挂载位置可用 `--model-path` 覆盖。

## GLM-5.3-Flash FP8

8 卡启动一个服务，默认端口 30222。两套 GLM Flash 都保留了原引擎要求的八个 NUMA 编号。

```bash
docker run "${common[@]}" --gpus all --cap-add SYS_NICE "$IMAGE" \
  --model glm53-flash-fp8 --numa 0,0,0,0,2,2,2,2
```

## GLM-5.3-Flash NVFP4

两个容器各看到 4 张卡。`--replica` 选择端口偏移，GPU 隔离由 Docker 完成。两组分别传入与本组显存、CPU 拓扑匹配的 NUMA 映射。每个副本需要独立的主机缓存预算。启动前按 NUMA 节点核对可用内存，不能只看整机总量。下面假设第一颗 CPU 对应节点 0、1，第二颗对应节点 2、3，每节点约 252 GiB。若主机拓扑不同，请按实际节点调整。

在一台配备 8 张 PCIe 互联 SM120 GPU 的主机上实测，每个 rank 的 KV 与 Mamba 主机池分别约为 55 和 41 GB。一个四卡副本把四个 rank 全绑到同一个节点会触发内存不足。下面的示例让每个节点分担两个 rank。应另外预留权重加载、页锁定和进程内存。

```bash
docker run -d --name flash-a "${common[@]}" --cap-add SYS_NICE --cap-add IPC_LOCK \
  --gpus '"device=0,1,2,3"' "$IMAGE" --model glm53-flash-nvfp4 \
  --replica 0 --numa 0,0,1,1,0,0,1,1
docker run -d --name flash-b "${common[@]}" --cap-add SYS_NICE --cap-add IPC_LOCK \
  --gpus '"device=4,5,6,7"' "$IMAGE" --model glm53-flash-nvfp4 \
  --replica 1 --numa 2,2,3,3,2,2,3,3
```

分别检查 30590、30591。两个副本不共享 KV 池，同一会话尽量回到同一端口。

## DeepSeek-V4.1-Flash

先审核权重目录中的自定义 Python 代码。启动器要求显式同意加载，默认端口 30169。Engram 主机表需要充足的系统内存。

```bash
docker run "${common[@]}" --gpus all --cap-add SYS_NICE --cap-add IPC_LOCK \
  "$IMAGE" --model dsv41-flash --trust-remote-code
```

<a id="hy41-flash"></a>

## HY4.1 Flash NVFP4

[单机示例](../../examples/hy41_flash.sh)在同一台主机上启动两个独立的四卡进程和一个 CPU Router。两个计算进程均传入 `--trust-remote-code`，运行前请审查 `RadixArk/Hy4.1-flash-NVFP4` 权重目录中的代码。为 `IMAGE` 指定本机已加载的镜像标签，例如 `metainfer:1.0.0-oss-<sha12>`，其中 `<sha12>` 为构建提交的前 12 位。保留原有镜像标签以便回滚。

此配方需要 DFly 2.1 和 BF16 Engram。预填充与解码两侧均将 Engram 分片存入 CPU 锁页内存，由 GPU 直接读取命中的行。仅这两份表就需预留至少 240 GiB 主机内存，并解除锁页内存限制。早期 HY4 Flash 的 `slot0` 权重不兼容。保留原始 `config.json` 中的 `dfly_block_size=8`，部署配方将验证窗口设为 5（1 个锚点和 4 个草稿 token）。两个进程使用 FP8 KV 缓存。默认 `--context-length 1048576` 限制单个请求的上下文长度，`--max-total-tokens 1050624` 限制每个进程的共享 token 池容量。

在仓库根目录运行。将示例地址替换为主机可达的内网 IPv4 地址。按 `nvidia-smi topo -m` 和 `ibdev2netdev` 的输出调整互不重叠的 GPU 分组、网卡名称和两块 HCA 的顺序。先预览[各角色配置](../reference/optimizations.zh-CN.md#hy41-flash-nvfp4)。设置 `WEIGHTS` 后，预览会检查权重元数据，无需分配 GPU。

```bash
export IMAGE="metainfer:1.0.0-oss-${SHA12:?Set SHA12 to the build commit prefix}"
export WEIGHTS=/absolute/path/to/Hy4.1-flash-NVFP4
export HOST_IP=192.0.2.10 INTERFACE=bond0 IB=mlx5_0,mlx5_1
export PREFILL_GPUS=0,1,2,3 DECODE_GPUS=4,5,6,7
for role in prefill decode router; do
  bash examples/hy41_flash.sh "$role" --dry-run
done
```

两个计算进程使用同一内网地址。预填充监听 32151，解码监听 32152，KV 引导端口为 32250。确认这些端口可用，再启动两个容器。

```bash
bash examples/hy41_flash.sh prefill
bash examples/hy41_flash.sh decode
```

等待两个计算进程完成权重加载，再检查健康状态。两端都通过后启动 Router。脚本为 `--prefill-host` 和 `--decode-host` 传入同一个 `HOST_IP`。Router 仅监听本机回环地址的 32153 端口。

```bash
curl -fsS "http://$HOST_IP:32151/health" &&
curl -fsS "http://$HOST_IP:32152/health" &&
bash examples/hy41_flash.sh router
```

Router 启动后检查就绪状态，发送一条请求，并在两个计算进程的日志中核对预填充和解码。停机时按[停机流程](#pd-shutdown)依次排空并停止 `hy41-flash-router`、`hy41-flash-prefill` 和 `hy41-flash-decode`。再次使用这些容器名之前，先保留日志并移除已停止的容器。

```bash
curl -fsS http://127.0.0.1:32153/readyz &&
curl -fsS http://127.0.0.1:32153/v1/completions -H 'Content-Type: application/json' -d '{"model":"/model","prompt":"The capital of France is","max_tokens":16,"temperature":0}'
```

<a id="glm54"></a>

## GLM-5.4 NVFP4

[三机示例](../../examples/glm54.sh)启动一个跨机预填充组、一个解码服务和一个 CPU Router。三台八卡主机使用同一份通过 `--all` 或 `--flash` 构建的镜像和同一份[权重](routing.zh-CN.md)。单个请求的输入与输出合计上限为 1,048,576 个 token。并发请求共享有限的 KV 空间。

| 阶段 | 主机和本机 GPU 编号 | 层数 | 并行方式 |
|---|---|---|---|
| 首段 | P0，0–3 | 26 | TP4，CP1 |
| 循环段 | P1，0–7 | 28，执行两次 | TP8，CP8 |
| 末段 | P0，4–7 | 24 | TP4，CP1 |
| 解码 | D，0–7 | 完整模型 | TP8，DCP4 |

两台预填充主机均启用 HiCache，将前缀保存在锁页内存中。建议每台预填充主机按约 1 TiB 内存规划，启动前核对可用内存和锁页额度，尤其关注缓存开销更大的循环段。解码端仅在显存中保留前缀。详见[并行方式与缓存复用](../reference/optimizations.zh-CN.md#glm-54-nvfp4)。

在三台主机的仓库根目录分别设置下列变量。替换为互通的内网地址，根据 `ibdev2netdev` 选择本机网口和 RDMA 设备，逐条链路核对 GID 索引。每台预填充主机需指定两个不同的设备。Mooncake 使用第一个设备向解码端传输 KV，NCCL 使用第二个设备。解码端使用单个设备。先审查权重中的代码，再设置 `TRUST_REMOTE_CODE=1`，脚本将为计算进程加上 `--trust-remote-code`。

```bash
export IMAGE="${IMAGE:-metainfer:all}" WEIGHTS=/absolute/path/to/GLM-5.4-NVFP4
export PREFILL_HOST=192.0.2.10 DECODE_HOST=192.0.2.12
export INTERFACE=bond0 GID_INDEX=3 TRUST_REMOTE_CODE=1
```

如果从归档导入镜像，在每台主机上将 `IMAGE` 设为 `docker load` 输出的标签。运行 `docker image inspect "$IMAGE" --format '{{.Id}}'`，确认三台主机的镜像 ID 一致。

每台主机只运行对应的一行，并在当前终端继续启动。P1 通过同一个 `PREFILL_HOST` 加入 P0。

```bash
# P0
export HOST_IP="$PREFILL_HOST" RANK=0 IB=mlx5_0,mlx5_1 ROLE=prefill
# P1
export HOST_IP=192.0.2.11 RANK=1 IB=mlx5_0,mlx5_1 ROLE=prefill
# D
export HOST_IP="$DECODE_HOST" IB=mlx5_0 ROLE=decode
```

先预览并检查各主机的启动计划。启动时让 P0 和 P1 同时加入，避免分布式初始化超时。P0 预留 30540（HTTP）、30541（KV 引导）和 30542（预填充初始化），D 预留 30540（HTTP）。

```bash
bash examples/glm54.sh "$ROLE" --dry-run &&
bash examples/glm54.sh "$ROLE" --check &&
bash examples/glm54.sh "$ROLE"
```

权重加载完成后，在 P0 检查两个 HTTP 服务并启动 Router。仅对 Router 覆盖 `HOST_IP`，让它监听回环地址上的 30452 端口。GLM-5.3 默认也使用此端口，请先确认端口空闲。

```bash
curl -fsS "http://$PREFILL_HOST:30540/health" &&
curl -fsS "http://$DECODE_HOST:30540/health" &&
HOST_IP=127.0.0.1 bash examples/glm54.sh router --dry-run &&
HOST_IP=127.0.0.1 bash examples/glm54.sh router --check &&
HOST_IP=127.0.0.1 bash examples/glm54.sh router
```

在 Router 主机查看 `/workers`，确认一个预填充组和一个解码服务均处于健康状态。示例将权重挂载到 `/model`，并将该路径用作模型 ID。自定义启动时请使用 `/v1/models` 返回的 ID。

```bash
curl -fsS http://127.0.0.1:30452/workers
curl -fsS http://127.0.0.1:30452/v1/models
curl -fsS http://127.0.0.1:30452/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"/model","messages":[{"role":"user","content":"6 乘以 7 等于多少？只回复数字。"}],"temperature":0,"max_tokens":192}'
```

检查 `choices[0].message.content` 中的答案是否为 `42`，并从日志确认三台主机都处理了该请求。测试长输入时，先套用对话模板再统计 token 数，并为输出预留空间。

按[停机步骤](#pd-shutdown)停止 `glm54-router`、`glm54-prefill-0`、`glm54-prefill-1` 和 `glm54-decode`，留出释放锁页内存的时间。

## GLM-5.3 NVFP4 与 HY4 NVFP4

两台预填充节点 P0、P1 共同处理一份输入，第三台 D 负责生成。每台 8 卡。每台都要设置前面的 `IMAGE`、`WEIGHTS` 和 `common`。下列示例使用文档保留地址，需换成跨节点可达的实际 IPv4。网卡名和 RDMA 设备名按节点填写。

```bash
P0=192.0.2.10
P1=192.0.2.11
D=192.0.2.12
MODEL=hy4
IB=mlx5_0
# GLM-5.3 使用下面两项替换上面两项
# MODEL=glm53
# IB=mlx5_0,mlx5_1,mlx5_2,mlx5_3

worker=(docker run "${common[@]}" --gpus all --device /dev/infiniband "$IMAGE"
        --model "$MODEL" --interface eth0 --ib "$IB" --gid-index 3)
```

在三台机器各自的终端运行对应一行。两台 P 要在分布式初始化超时前一起启动。管理网卡、RDMA GID、HCA 端口和 MTU 需要互通。示例中的四个 HCA 需在对应网络上互通。若仅一条链路可跨机互通，可在三台机器上都设为同一条已验证的 HCA，例如 `IB=mlx5_0`，并在 docker run 的镜像名之前添加 `-e NCCL_CROSS_NIC=0`。同时核对各节点的 GID 和路由。HY4 的 NCCL 按每个 HCA 的 1 号端口精确匹配。Mooncake 使用 `--host` 公告本机地址。

```bash
# P0
"${worker[@]}" --role prefill --host "$P0" --prefill-host "$P0" --rank 0
# P1
"${worker[@]}" --role prefill --host "$P1" --prefill-host "$P0" --rank 1
# D
"${worker[@]}" --role decode --host "$D"
```

| 配置 | P0 HTTP | KV bootstrap | P 初始化 | D HTTP | 对外服务 |
|---|---|---|---|---|---|
| `glm53` | 30114 | 30115 | 30116 | 30117 | Router 30452 |
| `hy4` | 31671 | 31672 | 31673 | 31674 | Router 31675 |

P 和 D 两侧的 `/health` 都成功后，再启动对应入口。工作进程的端口固定，以免与入口配置脱节。分布式库可能还使用额外动态端口。

### 同镜像 Router

在 P0 或能访问两端的节点上运行。沿用上面的 `MODEL`、`P0`、`D` 和 `IMAGE`。Router 使用 CPU，通过两端的服务信息识别预填充、解码与引导端口。使用显式配方时，Router 无需挂载权重。GLM 默认的服务 ID 跟随容器内模型路径，如果计算进程使用了其他路径，Router 也要指定相同的 `--model-path`。

```bash
docker run --rm --init --network host -e NVIDIA_VISIBLE_DEVICES=void \
  "$IMAGE" --model "$MODEL" --role router --host 127.0.0.1 \
  --prefill-host "$P0" --decode-host "$D"
```

从同一主机访问 `/readyz`，随后发送真实请求。对外提供服务前配置访问控制。

### GLM-5.3 可选的 llm-d 入口

已有 llm-d 部署可继续使用此方式。以下示例与内置 Router 占用同一个端口，请只启动一套入口。

在 P0 上运行 [生成器](../../examples/llmd.py)。需安装 Docker Compose 并能使用其引用的三个固定摘要镜像。外部入口负责为 P 和 D 配对请求，权重和推理由同一个 Meta-Infer 镜像承担。`--host` 必须等于 P0 地址。预留连续六个内部端口，输出目录必须尚不存在。

```bash
python3 examples/llmd.py --out ./llmd-run --host "$P0" --port 30452 \
  --internal-base 30460 --prefill "http://$P0:30114" --decode "http://$D:30117" \
  --bootstrap-port 30115
chmod 644 ./llmd-run/*.json
docker compose -p glm53 -f ./llmd-run/compose.json config --images
docker compose -p glm53 -f ./llmd-run/compose.json pull
docker compose -p glm53 -f ./llmd-run/compose.json up -d --pull never --no-build
```

已有离线镜像时省略 `pull`。停止入口使用 `docker compose -p glm53 -f ./llmd-run/compose.json down`。入口的健康检查只覆盖 D，仍需分别验证两端和一次真实流式请求。

## 确认请求能通过

将 `URL` 指向需要检查的外部入口或单机服务。先检查模型列表，再发送短请求。只对已授权的独立测试服务运行[预热与长文验证](../developer-guide/validation.zh-CN.md)。

```bash
URL=http://127.0.0.1:30222
curl -fsS "$URL/health"
curl -fsS "$URL/v1/models"
MODEL_ID=$(curl -fsS "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
python3 -c 'import json,sys; print(json.dumps(dict(model=sys.argv[1],messages=[dict(role="user",content="What is 2+3?")],stream=True,max_tokens=64)))' "$MODEL_ID" |
  curl -fsSN -H 'Content-Type: application/json' --data-binary @- "$URL/v1/chat/completions"
```

退出前用 `docker stop flash-a flash-b` 停止上述后台副本。前台容器可用 Ctrl+C 停止。

### 验证跨机预填充与解码

评估 HY4 的聊天输出时，请使用 `/v1/chat/completions` 和模型原生模板。短答案测试可设置 `"chat_template_kwargs": {"reasoning_effort": "no_think"}`。记录生成上限和触发长度截断的次数。五样本续写使用不同模板，请将两组结果分开报告。

在隔离、无需鉴权的测试网关上运行 [serving_probe.py](../../tests/serving_probe.py)。每次发送一个普通短请求和一个流式长请求，可能触发编译并占用缓存。脚本不清空缓存。短请求检查算术答案，长请求在重复文本中间插入取件码，要求可见答案准确返回该号码，并检查流式结束标志。实际输入长度取决于分词器，网关返回 usage 时可查看 token 数。

```bash
# 在运行 HY4 Router 的主机上使用上文的监听地址
python3 tests/serving_probe.py --profile hy4 --url http://127.0.0.1:31675 \
  --model hy4-experts-nvfp4 --output ./hy4-check

# GLM5.3 示例使用同镜像 Router，模型 ID 取实际服务端的名称
python3 tests/serving_probe.py --profile glm53 --url http://127.0.0.1:30452 \
  --model /model --output ./glm53-check
```

`--output` 可省略。指定时使用新目录，保留原始响应以便复核。结合两台预填充节点和解码节点的日志确认请求分工。两个请求只能检查基本功能和一条长输入，性能与质量评估需按[验证与复测](../developer-guide/validation.zh-CN.md)另行执行。

<a id="pd-shutdown"></a>

## 停止分离式服务

1. 先停止接收新请求，等在途流式响应结束、队列清空且 KV 交接完成，再停止 Router。保留各角色日志。
2. 对同一预填充组的所有节点并行发送 SIGTERM，首节点负责发送退出请求。只停止从节点会让它一直等待首节点的广播。解码端也在流量排空后停止。使用容器时，为进程退出、通信资源释放和显存回收留出时间，例如在各节点执行 `docker stop --timeout 130 "$container"`，其中 `container` 是本节点的服务容器名。
3. 核对容器退出码、日志和各卡显存。若出现 `Schedulers still alive`、对端提前断连或退出码 137，保留停机记录，查明原因后再复用设备。退出码 137 本身无法判断是否内存不足，应同时检查容器的 `State.OOMKilled` 和系统日志。

升级和回滚均按整组执行。新旧版本的预填充节点可能使用不同的退出协议，不要混用。
