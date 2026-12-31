# 参与 Meta-Infer 开发

[English](CONTRIBUTING.md) · [简体中文](CONTRIBUTING.zh-CN.md)

从[快速开始](docs/getting-started/quickstart.zh-CN.md)入手。每次变更聚焦一个模型、一项共享优化或一个部署问题。若发现潜在漏洞，请遵循[私下报告流程](SECURITY.zh-CN.md)。

## 配置开发环境

在仓库根目录执行命令。准备 Python 3.10 或更高版本、Bash、Make 和 `patch`。使用 Python 3.12 可与服务镜像保持一致。CPU 测试和启动预览使用 Python 标准库。

```bash
make test
make docs-check
```

在虚拟环境中安装开发依赖，检查代码风格、格式和本地文档构建。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
make lint
make docs-site
```

运行 `python3 -m http.server 8000 --bind 127.0.0.1 --directory site`，在浏览器中打开[本地站点](http://127.0.0.1:8000/)。搜索和版本选择无需 CDN。请在 Git 工作树中操作，并先暂存新增页面和链接目标。构建工具从索引读取路径，从工作树读取文件内容。

每次构建都会刷新以 [VERSION](VERSION) 命名的目录。要汇总多个已审阅版本的文档，在各自的工作树中运行 `python3 tools/build_docs.py --output-dir /absolute/path/to/site`，使用同一个初始为空的输出目录。最后构建希望作为默认入口的版本。分享站点前检查页面链接到的源码与目录清单。

可用 `pre-commit install` 启用[本地钩子](.pre-commit-config.yaml)。用 `make format` 格式化并检查差异。固定源码、补丁上下文、许可证和记录的输入需逐字节保留，修改可能导致补丁链失效。

## 选择修改位置

- 如果权重元数据足以[可靠识别模型](models/detection.py)，在[模型包](models/README.zh-CN.md)中声明特征。测试支持的权重、未适配的变体和元数据冲突。其他模型应保留原生路径。
- 将各角色的选项和环境变量写入[模型配方](models/README.zh-CN.md)。机器地址、凭据、权重和本地路径不得提交。示例使用文档保留地址。
- 在对应的补丁清单中记录上游改动，包括上游提交、输入输出摘要、许可证和声明。验证每个补丁能应用于干净的上游源码，并拒绝不兼容的输入。
- 隔离模型专属依赖。原生模式应保留上游 SGLang 和 FlashInfer 文件。命中优化配方后若组件缺失，报错应说明解决方法。

## 更新接口和构建输入

遵循[命名规范](docs/developer-guide/naming.zh-CN.md)。修改配方或环境变量注册表后运行 `make docs-update`，检查生成的[环境变量参考](docs/reference/environment-variables.zh-CN.md)，再运行 `make docs-check`。在[变更记录](CHANGELOG.zh-CN.md)中记录公开接口变化。部署模板或挂载调整时，同步更新升级检查。

命令变化时，同步更新中英文 README、快速开始及相关[部署指南](docs/deployment/serving.zh-CN.md)。移动页面后检查原链接。

[构建输入工具](tools/build_context.py)从 Git 索引选择路径并读取工作树内容。增删或重命名构建输入时，先暂存预期路径，再刷新和审阅清单。

```bash
python3 -B tools/build_context.py --write
git diff -- tools/build_context.txt models/
git status --short
# 暂存前检查生成的清单，包括新增文件。
git add -- tools/build_context.txt models/*/build_inputs.txt
python3 -B tools/build_context.py --check
```

检查 `models/<package>/build_inputs.txt` 中的新条目。[公共清单](tools/build_context.txt)和受影响的模型包清单应随改动一起提交。导出的源码归档可直接使用这些清单，无需 Git。不要将权重、密钥和构建缓存列入清单。

## 验证变更

检查 CPU 测试跳过的项目。完整回放需要准备[六个源码目录](docs/getting-started/dependencies.zh-CN.md)，再运行 `make replay`。任何跳过项都会导致此检查失败。

修改镜像组装或运行时激活逻辑后，构建受影响的变体。在可信构建机上使用以下命令检查完整镜像。

```bash
make image
make verify
make smoke
```

验证步骤对比镜像和源码，检查原生隔离与八套配方。冒烟测试需要 GPU，覆盖计算进程和路由器的参数解析。评估输出质量和吞吐前，另行验证实际生成。将可信镜像任务与未经审阅的提交放在独立环境中执行。

## 提交验证记录

说明受影响的配方、复现命令、已执行的检查和跳过的硬件测试。性能结论需附上硬件、拓扑、模型版本、上下文长度、并发、缓存状态、预热方式和对照基线。区分实测与预期效果，清除日志中的凭据和内部部署信息。

准备好回放输入后，维护者可用 `make release-source` 生成本地源码包，或用 `make release` 执行[完整候选版本流程](docs/developer-guide/release.zh-CN.md)。是否发布另行决定。
