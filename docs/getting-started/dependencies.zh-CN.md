# 构建依赖与离线测试

[English](dependencies.md) · [简体中文](dependencies.zh-CN.md)

[文档导航](../README.zh-CN.md) · [构建方式](build.zh-CN.md) · [验证范围](../developer-guide/validation.zh-CN.md) · [贡献指南](../../CONTRIBUTING.zh-CN.md)

## 选择环境

| 任务 | 准备工作 |
|---|---|
| 启动计划预览 | Python 3.10 及以上。读取本地模型配置时需要可读的 config.json |
| CPU 测试 | Bash、patch 和 Python 3.10 及以上版本。建议使用 Python 3.12 复现镜像环境。基础测试不要求 Docker、GPU、PyTorch 或权重 |
| 构建统一镜像 | Linux amd64、Python 3.10 及以上版本、Docker Buildx、Bash、tar、curl、sha256sum。构建任一统一镜像时需要支持 [COPY --exclude](https://docs.docker.com/reference/dockerfile/#copy---exclude) 的 Dockerfile 前端（1.19 及以上）。Git 工作树还需 Git。为基础镜像、BuildKit 缓存和最终镜像分别留出空间 |
| 运行优化配方 | 与镜像兼容的 NVIDIA 驱动、NVIDIA Container Toolkit、SM120 GPU 和相应权重。按[部署说明](../deployment/serving.zh-CN.md)核对显存、主机内存、NUMA、RDMA 和网关 |
| 运行其他模型 | 使用固定基座中的原生 SGLang。模型架构、量化、设备和显存需求由该版本的引擎决定 |

使用 `make` 目标需要 Make。构建脚本通过 `python3` 调用辅助工具，请确认该解释器满足版本要求。代码检查、格式化和本地文档站使用 [requirements-dev.txt](../../requirements-dev.txt) 中的开发依赖，安装方法见[贡献指南](../../CONTRIBUTING.zh-CN.md)。启动预览和基础 CPU 测试只用 Python 标准库。

## 固定输入

以下表格覆盖 `bash tools/build_public.sh --all` 的主要外部输入。精简构建会跳过未选择的扩展。变更依赖时同时复核上游条款和 [NOTICE](../../NOTICE)。基础镜像内的传递依赖随镜像摘要固定，本表不代替完整的软件物料清单。

| 来源 | 版本与校验入口 | 用途 |
|---|---|---|
| SGLang、FlashInfer | [base.lock](../../base.lock)，SGLang v1.0.0 `168f85b3`、FlashInfer 0.7.4 | 共享基座、原生运行时和 Step5 CUDA 编译器 |
| GLM-5.4 专用 SGLang | [模型锁定文件](../../models/glm54/base.lock)，按 Linux amd64 摘要固定 `lmsysorg/sglang:glm-5.4`，FlashInfer 0.7.8 | `--all` 与 `--flash` 中的 GLM-5.4 运行时和 Router |
| Tencent hpc-ops | [build_unified.sh](../../tools/build_unified.sh)，提交 `cb438203` 和归档 SHA-256 | HY4 IHC 算子 |
| SGLang Step5 预览 | [fetch.sh](../../models/step5/fetch.sh)，提交 `dfcafb2d` 和归档 SHA-256 | [Step5 源码与预填充、解码补丁](../deployment/step5.zh-CN.md) |
| llm-d 与 Envoy | [llmd.py](../../examples/llmd.py) 中的三个镜像摘要 | GLM5.3 可选的外部入口。使用内置 Router 时无需这些镜像 |

<a id="offline-build"></a>

## 准备离线构建

1. 在构建机和对应的 Docker builder 中缓存 [base.lock](../../base.lock) 指定的镜像。构建 `--all` 或 `--flash` 时，另缓存 [GLM-5.4 镜像](../../models/glm54/base.lock)供本机提取，或按下文设置 `METAINFER_GLM54_RUNTIME_DIR`。核对摘要，保留基础镜像供 `make verify` 使用。
2. 将固定版本的 hpc-ops 源码归档放在仓库根目录，命名为 `hpc.tar.gz`。构建 `--step5` 或 `--all` 时，另将 `METAINFER_STEP5_ARCHIVE` 设为 Step5 原始 tar.gz 的绝对路径。
3. 从源码根目录执行下列检查。若任一镜像或归档缺失，先补齐依赖。正常构建会尝试获取缺失的输入，Docker 构建步骤禁用网络仍允许构建器解析基础镜像。

```bash
(
set -eu
docker image inspect "$(cat base.lock)" >/dev/null
if [[ -n ${METAINFER_GLM54_RUNTIME_DIR:-} ]]; then
    test -d "$METAINFER_GLM54_RUNTIME_DIR/sglang"
    test -d "$METAINFER_GLM54_RUNTIME_DIR/site-packages"
    test -x "$METAINFER_GLM54_RUNTIME_DIR/bin/sgl-router"
else
    docker image inspect "$(cat models/glm54/base.lock)" >/dev/null
fi
echo "155fb10630cab35314135dbefb2cccf82b73da3f08e78cfb696cd48131d6e1d9  hpc.tar.gz" | sha256sum -c -
echo "671b0478395aa2dd81a663df398040eb44acfb341ef366cc2b8fc2ddcf6ecee0  ${METAINFER_STEP5_ARCHIVE:?}" | sha256sum -c -
python3 -B tools/build_context.py --check
)
```

上例覆盖完整镜像。精简镜像只需检查对应的输入。源码归档按原始字节校验，解压再打包会改变摘要。单独运行 `make image` 无需以下测试目录。

默认由 Docker 从固定镜像提取 GLM-5.4 构建输入。如果已经提取，请将 `METAINFER_GLM54_RUNTIME_DIR` 设为包含 `sglang/`、`site-packages/` 和 `bin/sgl-router` 的绝对目录。构建时会核对[输入摘要](../../models/glm54/inputs.lock)。CPU 回放时，`METAINFER_GLM54_SOURCE_DIR` 只指向其中的 `sglang/` 子目录。

在已缓存 GLM-5.4 镜像的机器上，用[输入校验工具](../../models/glm54/inputs.py)将文件提取到源码树外的新目录。复制到构建机时保留相对符号链接和可执行权限。环境变量需指向构建机上的实际路径。

```bash
offline=/absolute/path/to/glm54-runtime
METAINFER_GLM54_RUNTIME_DIR= python3 -B models/glm54/inputs.py --output "$offline"
export METAINFER_GLM54_RUNTIME_DIR="$offline"
```

## 离线 CPU 回放

常规检查从仓库根目录运行 `make test` 或 `bash tests/cpu.sh`。缺少上游目录时，依赖该目录的测试会显示 skipped。`make replay`、`make release-source` 和 `make release` 需要以下六个环境变量，请使用未修改的包目录并设置绝对路径。脚本在临时目录组合补丁，不写入原始包。

| 变量 | 对应的源码位置 |
|---|---|
| METAINFER_DSV41_SOURCE_DIR | base.lock 镜像内的 `/sgl-workspace/sglang/python/sglang`。共享配方与 Step5 也会读取 |
| METAINFER_FLASHINFER_SOURCE_DIR | 同一镜像的 `/opt/sglang/lib/python3.12/site-packages/flashinfer` |
| METAINFER_FLASH_FP8_SOURCE_DIR、METAINFER_FLASH_NVFP4_SOURCE_DIR | `base.lock` 镜像的 `/sgl-workspace/sglang/python/sglang`，两项指向同一目录 |
| METAINFER_STEP5_PREVIEW_SOURCE_DIR | 已校验预览源码中 `python/sglang` 的绝对路径 |
| METAINFER_GLM54_SOURCE_DIR | `models/glm54/base.lock` 指定的独立镜像内的 `/sgl-workspace/sglang/python/sglang` |

`METAINFER_STEP5_ARCHIVE` 用于构建，指向压缩包。`METAINFER_STEP5_PREVIEW_SOURCE_DIR` 用于回放，指向解压后的 Python 包。两个变量用途不同。

也可将以下示例保存在仓库外的临时脚本中，从仓库根目录运行。它从停止状态的容器导出源码。如果已设置 `METAINFER_GLM54_RUNTIME_DIR`，脚本会复用该目录。退出时会清理临时文件。需要在同一环境中准备发布候选时，将脚本末行替换为 `make release-source` 或 `make release`，以便在临时目录清理前完成回放。发布的其他前提见[发布指南](../developer-guide/release.zh-CN.md)。

```bash
set -euo pipefail
work=$(mktemp -d)
base_id=
glm54_id=
cleanup() {
    if [[ -n $base_id ]]; then docker rm -v "$base_id" >/dev/null; fi
    if [[ -n $glm54_id ]]; then docker rm -v "$glm54_id" >/dev/null; fi
    rm -rf "$work"
}
trap cleanup EXIT
echo "671b0478395aa2dd81a663df398040eb44acfb341ef366cc2b8fc2ddcf6ecee0  ${METAINFER_STEP5_ARCHIVE:?}" | sha256sum -c -
tar xzf "$METAINFER_STEP5_ARCHIVE" --strip-components=1 -C "$work" \
  sglang-dfcafb2d952b6472d62626b13f94bc7c4b482841/python/sglang
base_id=$(docker create --pull never "$(cat base.lock)" /bin/true)
pkg=/sgl-workspace/sglang/python/sglang
docker cp "$base_id:$pkg" "$work/base"
docker cp "$base_id:/opt/sglang/lib/python3.12/site-packages/flashinfer" "$work/flashinfer"
export METAINFER_DSV41_SOURCE_DIR="$work/base" METAINFER_FLASHINFER_SOURCE_DIR="$work/flashinfer"
export METAINFER_FLASH_FP8_SOURCE_DIR="$work/base" METAINFER_FLASH_NVFP4_SOURCE_DIR="$work/base"
export METAINFER_STEP5_PREVIEW_SOURCE_DIR="$work/python/sglang"
if [[ -n ${METAINFER_GLM54_RUNTIME_DIR:-} ]]; then
    export METAINFER_GLM54_SOURCE_DIR="$METAINFER_GLM54_RUNTIME_DIR/sglang"
else
    glm54_id=$(docker create --pull never "$(cat models/glm54/base.lock)" /bin/true)
    docker cp "$glm54_id:$pkg" "$work/glm54"
    export METAINFER_GLM54_SOURCE_DIR="$work/glm54"
fi
bash tests/cpu.sh --full
```

完整检查遇到缺失的目录、跳过的测试或未发现测试用例都会失败。它验证源码回放和接口约定。使用 [tests/all.sh](../../tests/all.sh) 核对已构建镜像，随后单独执行真实模型验证。
