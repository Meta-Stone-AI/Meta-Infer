# 准备本地发布候选

[English](release.md) · [简体中文](release.zh-CN.md)

[文档导航](../README.zh-CN.md) · [变更记录](../../CHANGELOG.zh-CN.md) · [依赖与离线回放](../getting-started/dependencies.zh-CN.md) · [验收步骤](validation.zh-CN.md)

仓库根目录的 [VERSION](../../VERSION) 指定版本号。以下命令在本地归档源码、构建镜像并校验产物，不会自动发布版本或推送镜像。

完整镜像的本地构建标签为 `metainfer:all`。分发时记录镜像标签、镜像 ID 和完整提交 ID。同一版本有多个构建时使用独立标签，例如 `metainfer:1.0.0-oss-<sha12>`，保留之前的镜像以便回滚。

## 1. 固定源码

在已提交全部预期改动的干净 Git 工作树中运行。先检查本次提交、版本、[公共构建输入](../../tools/build_context.txt)和各模型包的 `build_inputs.txt`。增删模型文件后，先暂存预期文件，再按[模型包接入指南](../../models/README.zh-CN.md)刷新并暂存对应清单。临时文件和本地权重应保存在构建输入之外。准备 Python 3.10 及以上版本、Bash、Make、patch 和[离线回放所需的六个环境变量](../getting-started/dependencies.zh-CN.md)。

```bash
git status --short
git rev-parse HEAD
cat VERSION
python3 -B tools/build_context.py --check
```

只需源码候选时运行 `make release-source`。它使用 `git archive` 导出当前提交，比对构建输入摘要，并在解压后的源码目录中执行 `make replay` 和 `make docs-check`。任何测试跳过都会导致回放失败。导出包中的 `.git_archival.txt` 保留完整提交 ID，解压后无需携带 `.git` 目录。输出目录使用版本号和提交的前 12 位。

```bash
make release-source
revision=$(git rev-parse HEAD)
version=$(cat VERSION)
out="dist/${version}-${revision:0:12}"
(cd "$out" && sha256sum -c SHA256SUMS)
tar -tzf "$out/Meta-Infer-$version.tar.gz" | sed -n '1,10p'
```

保留 `Meta-Infer-<version>.tar.gz`、`receipt.json` 和 `SHA256SUMS`。构建记录列出版本、提交、变体、固定镜像与输入文件摘要。校验和用于核对文件完整性，传输前还需通过可信渠道确认来源。不同 Git 和 gzip 版本生成的压缩字节可能不同。跨平台复核时，先按每个包各自的校验和验证，再比较 `gzip -dc "$out/Meta-Infer-$version.tar.gz" | sha256sum` 的结果和 `receipt.json`。

## 2. 构建并验证完整候选

在可信的 Linux amd64 构建机上另备支持 OCI 证明的 Docker Buildx、containerd 镜像存储、支持 `COPY --exclude` 的 Dockerfile 前端（1.19 及以上）、tar、curl、sha256sum 和一张可用于冒烟检查与数值验证的 SM120 GPU。按[依赖说明](../getting-started/dependencies.zh-CN.md)准备基础镜像和归档。离线构建可复用仓库根目录中的 `hpc.tar.gz`，Step5 归档使用 `METAINFER_STEP5_ARCHIVE` 的绝对路径。两份归档都需要通过摘要校验。GLM-5.4 需在本地保留固定镜像，或将 `METAINFER_GLM54_RUNTIME_DIR` 指向已校验的运行时目录。使用该目录回放补丁时，将 `METAINFER_GLM54_SOURCE_DIR` 指向其中的 `sglang/` 子目录。

可以直接运行 `make release`，也可以先生成源码候选，再对同一提交运行完整流程。未设置 `IMAGE` 时，候选标签默认为 `metainfer:rc-<sha12>`。以下示例显式使用该标签，维护者也可以设置其他独立标签。

```bash
revision=$(git rev-parse HEAD)
export IMAGE="metainfer:rc-${revision:0:12}"
make release
docker run --rm --pull=never "$IMAGE" --list-models
docker image inspect "$IMAGE" --format '{{.Id}} {{json .RootFS.Layers}} {{json .Config.Labels}}'
```

完整流程要求 `make replay` 零跳过并通过 `make docs-check`，使用固定提交的导出源码构建，再执行镜像与 GPU 检查。检查失败时先保留失败日志和对应提交，修复后重新生成候选。构建时将 BuildKit 的最小来源声明附在完整镜像的 OCI 索引中，并把三个阶段的摘要与 Buildx 元数据写入 `build-records.json`。本地镜像 ID 须与构建输出的摘要一致。成功后，同一输出目录中还会生成 `image.json`，记录镜像 ID、标签、平台、镜像层和已通过的检查，`SHA256SUMS` 也会同步更新。镜像保留在本机 Docker 中。输出目录只用于同一提交，勿混入其他文件。

- `make verify` 解析出本地镜像 ID，对照源码核验 OCI 标签 `org.opencontainers.image.version` 和 `org.opencontainers.image.revision`、镜像内 `/app/receipt.json`、应用文件、补丁输出和算子链接。它还对比原生 SGLang 与 FlashInfer，并在独立容器中激活八套配方。
- `make smoke` 检查计算进程和 Router 的导入与参数解析。该检查不加载权重或发起真实推理。
- `make dsv41-scales` 在同一个镜像 ID 上使用合成输入，检查 DeepSeek 解码分片的 MXFP8 缩放表、矩阵乘法和 CUDA Graph 重放。该步骤需要一张 SM120 GPU，选卡方式见 [GPU 微测](validation.zh-CN.md)。

## 3. 校验与分发镜像

镜像标签可被覆盖。分发前复核本地镜像 ID 与候选记录，审查镜像内的依赖、许可证和软件清单。源码包的许可与镜像所含依赖的许可需分别核对，详见 [NOTICE](../../NOTICE)。模型权重、用户输入、主机信息和私有访问凭据不得混入发布物。

如需离线交付，在仓库外的独立目录导出已核对的镜像。下例沿用上一步的 `IMAGE`。再次导出相同版本的构建时，设置 `RELEASE_TAG="metainfer:1.0.0-oss-${revision:0:12}"`，保留原有的 `metainfer:1.0.0` 标签。

```bash
RELEASE_TAG=${RELEASE_TAG:-metainfer:$(cat VERSION)}
docker tag "${IMAGE:?}" "$RELEASE_TAG"
export IMAGE="$RELEASE_TAG"
transfer=$(mktemp -d)
docker save "${IMAGE:?}" -o "$transfer/metainfer.tar"
(cd "$transfer" && sha256sum metainfer.tar > SHA256SUMS)
printf '%s\n' "$transfer"
```

### 分发前的离线审查

保留可信的完整发版目录及其校验和。在隔离环境安装并核对 [Syft](https://github.com/anchore/syft/releases) 的版本与下载摘要。以下示例使用 1.58.0。脚本在临时目录暂存校验过的 OCI 布局，供 Syft 直接读取大镜像层。将 `TMPDIR` 指向有足够空间的本地磁盘，至少预留一份镜像归档的大小，另加 Syft 扫描所需的临时空间。可通过 `SYFT` 指定程序的绝对路径。

```bash
revision=$(git rev-parse HEAD)
out="dist/$(cat VERSION)-${revision:0:12}"
bash tools/audit_distribution.sh "$out" "$transfer/metainfer.tar" "$transfer/review"
(cd "$transfer/review" && sha256sum -c SHA256SUMS)
```

[审查脚本](../../tools/audit_distribution.sh)核对发版文件、逐层摘要、BuildKit 声明与执行清单的关系，再离线生成 SPDX JSON 和 Syft 清单，交叉比对两端读取的配置摘要和执行清单摘要。任何镜像层中匹配到 Git 历史、环境配置文件或不安全路径都会导致检查失败。结果保存在新目录，失败时也会保留已写入的材料。核对 [第三方声明](../../THIRD_PARTY_NOTICES.zh-CN.md)、镜像内的实际包和许可文件，单独处理遗漏、未知许可、包含本机信息的路径和依赖自带代码。来源声明没有签名，不能单独确认构建者身份。发布签名需由获授权的发布者操作。

#### 单独检查镜像层

在可信机器上，用 Python 3.10 及以上版本读取已保存的单镜像 OCI tar 和独立保留的发版记录。归档需要支持随机读取，外层 tar 不要再压缩。以下命令适用于 `docker/Dockerfile.full` 的最终 `FROM scratch` 阶段。

```bash
python3 -B tools/audit_layers.py image.tar --image-json image.json --scratch --require-provenance > layers.json
```

- `--image-json` 校验 `image_id` 和有序的 `layers`。仅有完整的镜像 SHA-256 ID 时可改用 `--image-id`，支持清单、单架构索引描述符或配置摘要。
- 本流程要求 BuildKit SLSA v1 来源证明，保留 `--require-provenance`，并优先用可信的索引摘要绑定整个归档。脚本核对附加清单、空配置、in-toto 声明的大小及摘要，并要求索引引用和两处 subject 都指向同一执行清单。缺少证明时，默认模式报告 `provenance: null`，严格模式失败。两种模式均拒绝异常证明和其他附加物。声明与镜像匹配无法证明构建者身份。
- 直接继承基座的镜像改用 `--base-layers base.json`，该文件为可信基座 `RootFS.Layers` 的 JSON 数组。只有完整前缀匹配才计为继承层。未指定来源则标记为 `unknown`。从其他构建阶段复制进来的文件属于新增层，无法从层摘要推断其原始来源。
- 退出码 0 表示清单、配置、各层存储摘要和解压后 `diff_id` 验证通过。输出按层累计路径类别，保留已被后续层覆盖或删除的历史记录，并单列删除标记。每类每种来源最多展示 5 个路径样本，层号从 0 开始。分享报告前，请移除路径中的敏感信息。
- 名称匹配存在误报和遗漏。脚本不读取文件内容做敏感信息识别，不恢复最终文件视图，也不验证签名。它仅支持原始 tar 或 gzip 层，遇到多镜像、未引用载荷、摘要不一致或不支持的格式时以非零状态退出。

### 在目标节点复核

通过可信渠道传输镜像归档和校验记录。以下命令在运行节点的传输目录执行，`IMAGE` 与构建时相同。

```bash
sha256sum -c SHA256SUMS
docker load -i metainfer.tar
docker run --rm --pull=never "${IMAGE:?}" --list-models
docker image inspect "$IMAGE" --format '{{.Id}} {{json .RootFS.Layers}} {{json .Config.Labels}}'
```

确认各节点的清单包含八套配方和原生运行时。不同存储后端显示的 ID 可能分别指向 OCI 清单与配置。此时核对传输归档摘要、清单引用的配置摘要及按顺序排列的镜像层。基础镜像和中间标签仅用于构建或对照测试。

## 4. 验证服务并准备回滚

按[部署命令](../deployment/serving.zh-CN.md)和 [Step5 双机指南](../deployment/step5.zh-CN.md)逐项检查。

| 路径 | 最低检查内容 |
|---|---|
| 原生 | 在同一未适配权重上核对自动选择、普通响应和流式结束标志 |
| HY4、GLM-5.3 | 两台预填充和一台解码节点，使用同镜像 Router 分别发送短请求和长文取件码请求 |
| [GLM-5.4 NVFP4](../deployment/serving.zh-CN.md#glm54) | 检查三段预填充及向解码端的 KV 交接。通过 Router 验证短请求、长上下文检索与重复前缀。在独立容器中复核原生引擎和其他配方。 |
| [HY4.1 Flash](../deployment/serving.zh-CN.md#hy41-flash) | 在单机上分别为两个角色分配四张卡，检查 FP8 KV 交接并通过 Router 核对短请求与流式响应。 |
| Step5 | 一台预填充、一台解码，核对预编译、异构 KV 传输和 Router 响应 |
| GLM Flash FP8、NVFP4 | 检查每个副本的 NUMA、GPU 可见性、实际权重加载和生成结果 |
| DeepSeek | 检查权重代码来源、模型识别、并行拓扑和真实输出 |

每条结果记录提交、镜像、模型版本、硬件、拓扑、命令和通过的检查层级。缺失权重或硬件时单列未验证项。

保留上一版镜像标识、参数和外部挂载。确认新镜像所有角色可用后再切换入口流量。避免跨版本混用预填充和解码端的 KV 布局。按[停机流程](../deployment/serving.zh-CN.md#pd-shutdown)检查所有角色正常退出、显存释放。回滚时按原拓扑恢复整组服务，重新检查每个角色和入口。

### 复核回滚目标和进程状态

仅留存旧标签无法确认可回滚。用实际权重和相同拓扑提前启动留存镜像，对照流式结束、长文检索和多轮输出。DeepSeek V4.1 Flash 还要确保权重加载后的 FlashInfer 自动调优和图捕获通过。遇到 `b_descale` 形状错误时，停用这个回滚目标。若向旧分支移植了修复，记录基线、完整补丁摘要、构建和镜像 ID，按新镜像单独验证。两版共享的改动仍可能同时失效。

每个 worker 用独立目录保存完整日志和容器状态。不要为待检查的 worker 使用 `--rm`。停止并确认退出后，在仓库根目录执行以下命令，其中 `container` 为容器名或 ID。

```bash
docker logs "$container" >worker.log 2>&1
docker inspect --format '{{json .State}}' "$container" >worker-state.json
python3 -B release/check_shutdown.py worker-state.json worker.log
```

检查程序返回 1 表示发现进程异常、被迫清理或非零退出，2 表示输入无效，3 表示缺少停机信号或存在告警需要人工核对。返回 0 表示给定记录中未命中已知异常，仍需检查日志完整性、容器身份、Router、在途请求和 GPU 资源。按首次 SIGTERM 前后分别统计告警行数。TCPStore 断连和 nanobind 对象释放提示不等于同样数量的故障。保留原始输出，复核告警发生阶段及重复启动时的资源变化。

### 生成镜像审查摘要

在完成镜像审计后，将下方 `review` 指向审计目录，`out` 指向同一版本的构建输出。摘要只列出镜像身份、归档摘要和记录数。出现不一致时命令失败。校验清单和输入应来自可信定版记录。

```bash
python3 -B release/summary.py "$out/image.json" "$review" > release-summary.json
```

摘要不包含本地文件名、包列表或构建会话。它不能替代完整 SBOM、签名、归档字节验证或依赖分发许可复核。若最终镜像从空文件系统复制系统目录，包数据库可能缺失。应从对应的构建阶段提取包名、版本和文件列表，对照最终路径逐项核验文件摘要或链接目标，单列无法匹配的条目。不可将两个扫描格式或不同来源的包记录直接相加。
