# 选择优化配方与原生 SGLang

[English](routing.md) · [简体中文](routing.zh-CN.md)

[文档导航](../README.zh-CN.md) · [构建镜像](../getting-started/build.zh-CN.md) · [优化配方的部署参数](serving.zh-CN.md) · [交付检查](../developer-guide/validation.zh-CN.md)

使用 docker/Dockerfile.base 构建的镜像及其 Step5、Flash 扩展提供原生运行时。旧版五运行时镜像没有原生副本。请先检查当前镜像中实际包含的能力。

```bash
IMAGE=metainfer:all
docker run --rm "$IMAGE" --list-models
```

输出中 `native` 表示原生文件清单存在。每套配方的 `profile` 和 `packaged` 分别表示有配置、以及同时有配置和运行时目录。运行时启动时才校验相关文件。源码目录中的预览不代表任何镜像已经打包。

## 启动一个本地模型

将 WEIGHTS 设为容器外的权重目录。以下示例使用一套未经 Meta-Infer 适配、可在单卡运行的上游模型。第一条命令只查看选择结果。第二条命令在容器内启动实际服务，端口仅发布到本机回环地址。

```bash
IMAGE=metainfer:all
mount=(-v "${WEIGHTS:?}:/model:ro")
docker run --rm "${mount[@]}" "$IMAGE" --model-path /model --dry-run
docker run --rm --gpus 1 --shm-size 4g -p 127.0.0.1:30000:30000 "${mount[@]}" \
  "$IMAGE" --mode auto --model-path /model --host 0.0.0.0 --port 30000 -- --tp-size 1
```

`--` 后的参数数组只交给原生引擎，顺序与重复项保留。请把模型路径、是否信任权重代码和启动器选项放在分隔符前。避免在预览中传入机密参数，启动计划会显示命令行。上游模型 ID 由 SGLang 解析，可能访问网络。离线部署请挂载完整权重并配置离线环境。

## 模式和失败行为

| 用法 | 结果 |
|---|---|
| 省略 --mode 或使用 auto | 读取本地 config.json，唯一命中时选用优化，否则交给基础引擎 |
| --model hy4 等已注册配方 | 固定使用该优化。已有角色、设备和网络参数继续有效 |
| --mode optimized | 要求匹配优化，未知模型直接报错 |
| --mode native | 跳过匹配，直接交给原生引擎。不能与 --model 同用 |
| 已命中配方但镜像缺少组件、参数冲突或设备不符合要求 | 明确报错，按提示更换镜像或修正部署。需要原生对照时另起容器并显式指定 native |

自动识别只读 JSON，优先检查架构或 model_type、文本层数、适用的隐藏维度及权重量化。识别过程不执行权重代码，也不根据目录名或 KV 类型猜测。缺少可识别元数据时交回上游；损坏的 JSON 会在自动模式报错。同架构的其他权重版本未必符合已发布的部署条件，请核对 [匹配规则](../../models/detection.py)。显式指定配方时会拒绝已知矛盾。大部分配方允许部分字段缺失。由于早期权重使用相同架构，HY4.1 Flash 即使显式指定也需要完整的识别字段。需要执行受信权重代码的配方须显式传入 --trust-remote-code。

GLM-5.3 和 [GLM-5.4 NVFP4](serving.zh-CN.md#glm54) 的层数和隐藏维度相同。即使显式选择 GLM-5.4，也要核对[权重识别条件](../../models/README.zh-CN.md)，保留 `text_config` 中的 `loop_prelude_layers=26`、`loop_layers=28`、`loop_cycles=2` 和 `loop_coda_layers=24`。Router 使用 `--model glm54-nvfp4`。预填充和解码端需先审查权重中的代码，再传入 `--trust-remote-code`。

自动选择不会推断集群拓扑。多机服务仍需指定角色、地址、网络和 HCA，GLM Flash 仍需 NUMA 映射。Router 不读取权重，使用显式配方。以下示例预览 HY4 解码端，并对同一权重预览原生参数。原生支持取决于固定基座。

```bash
IMAGE=metainfer:all
mount=(-v "${WEIGHTS:?}:/model:ro")
docker run --rm "${mount[@]}" "$IMAGE" --mode optimized --role decode \
  --host 192.0.2.12 --interface eth0 --ib mlx5_0 --dry-run
docker run --rm "${mount[@]}" "$IMAGE" --mode native --dry-run -- --tp-size 8
```

## 启动前后如何判断

- --dry-run 打印 mode、model、reason、argv 和计划设置的环境变量，无需 GPU。--check 在目标容器中激活运行时并导入引擎解析参数，跳过权重加载和硬件预检。
- 实际启动优化 Worker 时，启动器用目标解释器在单独进程检查可见 GPU 数与 SM120，并核对网络接口及可见的 RDMA、NUMA 设备。该步骤无法保证显存、主机内存或网络连通性。原生路径由 SGLang 自行判断设备支持。
- 每个容器只能激活一套运行时。原生启动核验优化可能影响的路径，使用独立编译缓存并清理模型专属环境变量。优化启动只在当前容器可写层应用对应文件。应用失败后请重新创建容器。不要跨容器共享引擎安装目录或运行时激活目录。
- 启动日志中的 runtime 表示选定配方。判断某个内核是否实际执行，还需要对应请求的运行记录。不同模型架构、权重格式、并行参数和硬件的支持范围以固定上游和各配方为准。
