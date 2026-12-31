# 预览启动计划并检查服务镜像

[English](quickstart.md) · [简体中文](quickstart.zh-CN.md)

[文档导航](../README.zh-CN.md) · [常见问题排查](troubleshooting.zh-CN.md)

## 前置要求

| 项目 | 镜像构建 / CPU 预览 | GPU 推理部署（SM120 配方） |
| --- | --- | --- |
| **操作系统与架构** | Linux `amd64` | Linux `amd64` |
| **Python** | 3.10 及以上 | 容器内置 |
| **容器运行时** | Docker Engine + Docker Buildx | + NVIDIA Container Toolkit |
| **基础工具** | `make`、`bash`、`tar`、`curl`、`sha256sum`、`git` | — |
| **硬件要求** | 纯 CPU（无需 GPU 与模型权重） | NVIDIA SM120（实测配置为 PCIe 互联、每卡 84 GB GDDR7）；多机 PD 需 RDMA/IB 互联 |

## 在 CPU 上预览

在仓库根目录使用 Python 3.10 或更新版本运行下列命令。预览不会连接示例地址，也不会加载模型权重。

```bash
python3 -m metainfer --model hy4 --role decode --host 192.0.2.12 \
  --interface eth0 --ib mlx5_0 --dry-run

python3 -m metainfer --model step5 --role router \
  --prefill-host 192.0.2.10 --decode-host 192.0.2.12 --dry-run
```

检查输出 JSON 的 `model`、`role`、`argv` 和 `env`。第一条命令生成 HY4 解码进程的启动计划，第二条命令生成连接预填充和解码节点的 Step5 Router 计划。预览会显示参数，避免传入敏感信息。

## 构建完整镜像

在 Linux amd64 上准备 Docker Buildx、Make、Bash、tar、curl 和 sha256sum。首次构建会下载[固定的依赖](dependencies.zh-CN.md)。构建和查看清单均无需 GPU。

```bash
make image
docker run --rm metainfer:all --list-models
```

确认 `native: true`，且八套配方均为 `packaged: true`。保留基础镜像，在本机用 `make verify` 检查运行时文件与激活流程。精简镜像和离线环境请参阅[构建指南](build.zh-CN.md)。

## 选择服务

- 普通单卡模型使用[原生 SGLang](../deployment/routing.zh-CN.md)。只有走原生路径时才可用 `--` 透传引擎参数。
- SM120 优化配方按[部署拓扑](../deployment/serving.zh-CN.md)准备设备、权重和独立容器。实际启动前替换示例地址和网卡名。[Step5 双机](../deployment/step5.zh-CN.md)有单独的参数要求。
- [GLM-5.4 NVFP4](../deployment/serving.zh-CN.md#glm54) 使用两台八卡主机做预填充，另一台八卡主机做解码。启动前分别核对两台预填充主机的可用内存。
- 在镜像中使用 `--check` 验证导入和参数解析。服务启动后，先检查短请求与流式响应，再进行[性能复测](../developer-guide/validation.zh-CN.md)。
