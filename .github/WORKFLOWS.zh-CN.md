# GitHub Actions 与本地发版验证

[English](WORKFLOWS.md) · [简体中文](WORKFLOWS.zh-CN.md)

本目录提供 [Issue 模板](ISSUE_TEMPLATE)、[PR 模板](PULL_REQUEST_TEMPLATE.md) 与两条自动化验证工作流。GitHub 默认从主分支读取这些模板，维护 [workflows](workflows) 时请保持与 [安全说明](../SECURITY.zh-CN.md) 和 [发版指南](../docs/developer-guide/release.zh-CN.md) 一致。

## 工作流说明

- [Verify](workflows/verify.yml) 在推送到任意分支、创建或重新打开 PR、更新 PR 提交时触发。只读 CPU Runner（`metainfer-cpu-py312`）需要 Python 3.12 和 `requirements-dev.txt` 中的依赖，依次执行 `make test`、`make docs-check`、`make lint`、`make docs-site` 和构建上下文检查。
- [Release](workflows/release.yml)：仅支持在受保护的发版标签（`vX.Y.Z`）上手动触发（`workflow_dispatch`），构建前会严格校验标签保护状态、仓库身份与目标提交 SHA。

## Runner 安全边界

- **切勿在接收外部 PR 的公开仓库中挂载自建 GPU Runner**，防止未受信任的 PR 修改工作流触发 GPU 执行。
- 保持 `verify.yml` 严格纯 CPU 且只读权限。
- GPU 冒烟测试与完整候选镜像构建应在隔离的 SM120 主机上使用预置离线依赖执行。

## 准备离线 GPU 输入

在 SM120 主机上安装 Git、Python 3.12、Bash、Make、`patch`、`tar`、`cmp`、`sha256sum`、Docker Buildx 与 NVIDIA Container Toolkit，预加载 [base.lock](../base.lock) 中固定的基础镜像，并按 [依赖说明](../docs/getting-started/dependencies.zh-CN.md) 放置只读输入：

| 路径 | 输入内容 |
| --- | --- |
| `/opt/metainfer-ci/glm54` | 从固定的 GLM-5.4 镜像提取的运行时目录，含 `sglang/`, `site-packages/`, `bin/sgl-router` |
| `/opt/metainfer-ci/base` | 基础 SGLang 源码包（`METAINFER_DSV41_SOURCE_DIR`、`METAINFER_FLASH_FP8_SOURCE_DIR`、`METAINFER_FLASH_NVFP4_SOURCE_DIR`） |
| `/opt/metainfer-ci/flashinfer` | 基础 FlashInfer 源码包（`METAINFER_FLASHINFER_SOURCE_DIR`） |
| `/opt/metainfer-ci/python/sglang` | Step-5 预览源码目录（`METAINFER_STEP5_PREVIEW_SOURCE_DIR`） |
| `/opt/metainfer-ci/preview.tar.gz` | Step-5 原始压缩包（`METAINFER_STEP5_ARCHIVE`） |
| `/opt/metainfer-ci/hpc.tar.gz` | 复制到仓库根目录的 hpc-ops 原始压缩包 |

## 本地验证

```bash
python3 -B -m unittest discover -s tests -p test_release_workflow.py
```

在隔离 GPU 主机上执行完整本地发版验收的步骤见 [发版指南](../docs/developer-guide/release.zh-CN.md)。
