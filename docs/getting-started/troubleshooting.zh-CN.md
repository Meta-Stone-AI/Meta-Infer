# 常见问题与排查指南

[English](troubleshooting.md) · [简体中文](troubleshooting.zh-CN.md)

[文档导航](../README.zh-CN.md) · [快速开始](quickstart.zh-CN.md) · [部署指南](../deployment/serving.zh-CN.md)

## 镜像构建问题

### 执行 `make image` 报 `COPY --exclude` 或 Buildx 语法错误
Meta-Infer 依赖较新版本的 Docker Buildx 与 BuildKit 前端。请先确认 `docker buildx version` 可用；如宿主机 Docker 版本较旧，请升级 Docker Engine / Buildx 并确保开启 BuildKit（`DOCKER_BUILDKIT=1`）。

### 首次构建长时间无输出或下载依赖超时
首次运行 `make image` 会先在宿主机侧通过 `curl` 静默拉取[固定上游归档](dependencies.zh-CN.md)（`preview.tar.gz` 与 `hpc.tar.gz`），并默认拉取 `base.lock` 和 `models/glm54/base.lock` 指定的镜像。请为两份源镜像、构建缓存和最终镜像预留足够的磁盘空间。在国内直连 GitHub 较慢时，命令行可能数分钟无输出。建议运行 `make image` 前配置 `HTTPS_PROXY` / `HTTP_PROXY`，或按[依赖与离线准备](dependencies.zh-CN.md)预先下载归档并通过 `METAINFER_STEP5_ARCHIVE` 及仓库根目录 `hpc.tar.gz` 传入。

### 增删文件后 `tools/build_context.py --check` 报错
新增、删除或重命名受 Git 跟踪的文件后，先执行 `git add -A` 暂存变更，再运行 `python3 -B tools/build_context.py --write` 刷新构建输入清单。

## 启动与路由问题

### 模型未命中优化配方，自动回退到了原生 SGLang
默认 `--mode auto` 会读取权重目录下的 `config.json` 自动匹配配方。如希望未命中时直接报错排查，请显式传入 `--mode optimized`，或先用 `python3 -m metainfer --model <配方名> --role <角色> --dry-run` 检查生成的启动计划。

### 计算进程提示需要信任权重中的代码
`dsv41-flash`、`step5`、`hy41-flash` 和 `glm54-nvfp4` 的计算进程需要显式传入 `--trust-remote-code`。请先审查权重目录内的 Python 文件。[GLM-5.4 示例](../deployment/serving.zh-CN.md#glm54)通过 `TRUST_REMOTE_CODE=1` 传入该参数。

### 多机 PD 分离集群无法建立 KV 传输
请核对 `--interface` 是否为节点实际通信网卡名（如 `eth0`），`--ib` 是否为可用 RDMA / InfiniBand 设备名（可通过 `ibv_devinfo` 查看，如 `mlx5_0`）。同时确保 Prefill、Decode、Router 各自运行在独立的新建容器中。

### GLM-5.4 只有一台预填充主机启动

同时启动[两个预填充进程](../deployment/serving.zh-CN.md#glm54)。两台主机的 `PREFILL_HOST` 都填 rank 0 的地址，`HOST_IP` 各填本机地址。确认 rank 1 能访问 rank 0 的 30542 端口。每台预填充主机的 `IB` 需填写两个不同的 RDMA 设备，第一个传输 KV，第二个供 NCCL 使用。

## 性能与硬件排查

### 双 NUMA 纯 PCIe 服务器吞吐低于预期
在无 NVLink 的 8 卡 PCIe 服务器上，跨 NUMA 通信会显著增加延迟。请直接沿用 `python3 -m metainfer --dry-run` 生成的 NUMA 亲和拓扑（例如 `glm53-flash-nvfp4` 双 4 卡副本分别绑定至 NUMA 0 / GPU 0–3 与 NUMA 1 / GPU 4–7）。

### 加载大权重前如何快速检查镜像环境
在申请多机 GPU 或加载数百 GB 权重前，可先在镜像内传入 `--check` 参数，快速验证引擎导入、算子绑定与参数解析是否正常。
