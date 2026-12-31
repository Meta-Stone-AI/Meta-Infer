# 构建统一镜像

[English](build.md) · [简体中文](build.zh-CN.md)

[文档导航](../README.zh-CN.md) · [依赖与离线准备](dependencies.zh-CN.md) · [验证指南](../developer-guide/validation.zh-CN.md) · [准备发布候选](../developer-guide/release.zh-CN.md)

在 Linux amd64 上准备 Python 3.10 及以上版本、Bash、Docker Buildx、支持 `COPY --exclude` 的 Dockerfile 前端、tar、curl 和 sha256sum。使用能读取本机镜像的 Docker builder。Git 工作树还需安装 Git。以下命令从源码根目录执行，构建阶段无需 GPU 或权重。

## 选择镜像

| 命令 | 默认本地标签 | 除原生 SGLang 外包含的配方 |
|---|---|---|
| `make image` 或 `bash tools/build_public.sh --all` | `metainfer:all` | 全部八套 |
| `bash tools/build_public.sh --base` | `metainfer:single-p1` | HY4、HY4.1 Flash、GLM-5.3、DeepSeek V4.1 Flash |
| `bash tools/build_public.sh --step5` | `metainfer:with-step5` | 基础四套和 Step5 |
| `bash tools/build_public.sh --flash` | `metainfer:compat-p1` | 基础四套、GLM Flash FP8 和 NVFP4、GLM-5.4 NVFP4 |

无参数调用 `bash tools/build_public.sh` 会构建完整镜像。仅需四套基础配方的脚本请显式指定 `--base`。`IMAGE` 指定最终标签，`SINGLE`、`WITH_STEP5` 可指定中间标签。为各阶段使用不同名称。构建脚本只把镜像加载到本机。

首次构建会获取缺失的[固定输入](dependencies.zh-CN.md)。Docker 的 `RUN` 步骤关闭网络。基础镜像由 [base.lock](../../base.lock) 固定。[Flash](../reference/glm53-flash.zh-CN.md) 的 [构建阶段](../../docker/Dockerfile.full)也使用该摘要。[Step5](../deployment/step5.zh-CN.md) 还需要预览源码归档。

`--all` 和 `--flash` 还会从[固定的 GLM-5.4 镜像](../../models/glm54/base.lock)或[本地副本](dependencies.zh-CN.md#offline-build)单独打包 SGLang 源码、依赖及 Router。只有 `glm54-nvfp4` 选用该运行时。`--base` 与 `--step5` 只需共享基础镜像。

## 核对源码和构建记录

[构建工具](../../tools/build_context.py)按阶段从[公共清单](../../tools/build_context.txt)和各[模型包](../../models/README.zh-CN.md)的 `build_inputs.txt`选取文件。Git 工作树中的清单必须与构建路径下的 Git 索引一致，构建时读取工作区中的实际内容。新增、删除或重命名输入时，先暂存相关路径，再按[贡献指南](../../CONTRIBUTING.zh-CN.md)更新清单。修改现有文件内容无需重写路径清单。无 Git 的源码包直接使用随包清单。

```bash
python3 -B tools/build_context.py --check
make image
docker run --rm metainfer:all --list-models
docker image inspect metainfer:all --format '{{json .Config.Labels}}'
```

完整镜像应报告 `native: true` 且八套配方均为 `packaged: true`。清单说明文件已打包，运行时还要校验摘要。

- `org.opencontainers.image.version` 读取根目录的 [VERSION](../../VERSION)。`org.opencontainers.image.revision` 记录 Git 提交，存在已跟踪文件改动时附加 `-dirty`。
- 使用 `git archive` 导出的源码通过 `.git_archival.txt` 保留提交 ID。无 Git 且没有有效提交记录的源码副本使用 `unknown`。
- [构建记录](../../tools/release_receipt.py)在临时目录生成，镜像中的 `/app/receipt.json` 保存版本、提交、构建变体、基础镜像摘要及清单中各文件的 SHA-256。hpc-ops 和 Step5 上游归档由构建脚本单独校验。

## 检查完整镜像

```bash
make verify IMAGE=metainfer:all
make smoke IMAGE=metainfer:all
```

保留构建时使用的源码和基础镜像。`make verify` 将本地标签解析为镜像 ID，核对 OCI 标签、构建记录、应用文件、补丁输出与算子链接，再比较原生包并在独立容器中逐一激活八套配方。源码或标签发生变化后，先核实版本是否匹配。`make smoke` 需要 GPU，检查引擎导入、参数解析和 Router。实际推理另按[服务验证](../developer-guide/validation.zh-CN.md)执行。

## 用本地权重检查基础配方

[四个计算角色的检查](../../tests/single.sh)直接调用基础镜像中的解释器。准备 GPU，以及 `WEIGHTS_ROOT` 下的 `Hy4-NVFP4` 和 `GLM-5.3-NVFP4` 两个权重目录。

```bash
IMAGE=metainfer:single-p1 bash tools/build_public.sh --base
IMAGE=metainfer:single-p1 WEIGHTS_ROOT=/data/models bash tests/single.sh
```

脚本检查源码路径、文件摘要、模块导入、参数和 JIT 规格。完整权重加载与长上下文生成还需服务验证。按[部署指南](../deployment/serving.zh-CN.md)分配节点和入口，每个容器运行一个角色。分别挂载可写的 `/tmp/mi-single` 保留编译缓存，避免覆盖镜像内的源码或 `PYTHONPATH`。
