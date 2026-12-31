# Meta-Infer 文档

[English](README.md) · [简体中文](README.zh-CN.md)

[项目首页](../README.zh-CN.md) · [快速开始](getting-started/quickstart.zh-CN.md)

## 按任务查阅

| 目标 | 入口 |
|---|---|
| 第一次使用 | [预览启动计划](getting-started/quickstart.zh-CN.md) · [构建统一镜像](getting-started/build.zh-CN.md) · [依赖与离线回放](getting-started/dependencies.zh-CN.md) · [常见问题排查](getting-started/troubleshooting.zh-CN.md) |
| 部署服务 | [模型识别与原生回退](deployment/routing.zh-CN.md) · [单机、三机和 Router](deployment/serving.zh-CN.md) · [GLM-5.4 三机](deployment/serving.zh-CN.md#glm54) · [HY4.1 Flash 单机](deployment/serving.zh-CN.md#hy41-flash) · [Step5 双机](deployment/step5.zh-CN.md) |
| 查配置与实现 | [环境变量](reference/environment-variables.zh-CN.md) · [八套配方的算子与分派](reference/optimizations.zh-CN.md) · [KV 布局](reference/kv-cache-layout.zh-CN.md) |
| 核对模型适配 | [DeepSeek V4.1 Flash](reference/deepseek-v41-flash.zh-CN.md) · [GLM-5.3-Flash](reference/glm53-flash.zh-CN.md) |
| 参与开发 | [贡献指南](../CONTRIBUTING.zh-CN.md) · [命名规范](developer-guide/naming.zh-CN.md) · [扩展模型与引擎](developer-guide/extensions.zh-CN.md) |
| 测量性能 | [运行可复现的诊断和对照实验](../benchmarks/README.zh-CN.md) |
| 验证与交付 | [CPU、镜像、GPU 与集群回归](developer-guide/validation.zh-CN.md) · [候选镜像与回滚](developer-guide/release.zh-CN.md) |

## 代码导航

| 路径 | 职责 |
|---|---|
| [metainfer](../metainfer) | CLI、参数校验、模型识别调用和容器内激活。先读 [resolve](../metainfer/plan.py) 和 [main](../metainfer/__main__.py) |
| [models](../models) | 每个模型包声明角色和算子约束，并保存自己的部署配方与实现。[detection.py](../models/detection.py) 只读取权重元数据 |
| [模型包内的配方](../models/README.zh-CN.md) | 按角色声明服务参数与环境变量。options 使用参数名到参数值数组的映射，空数组表示开关 |
| [engine/sglang](../engine/sglang) | 生成计算进程和 Router 的命令，校验拓扑 |
| [mi_runtime](../mi_runtime) | 管理角色环境、编译缓存、KV 布局与算子调用 |
| [kernels](../kernels) | 注意力、MoE、通信、量化、KV 与投机解码实现 |
| [patches/common](../patches/common) | 跨模型共享的上游补丁及清单。模型专用补丁和优化见[实现索引](reference/optimizations.zh-CN.md) |
| [docker](../docker) 与 [tools](../tools) | 分阶段构建、校验和打包。Step5 独立编译阶段与 [CUDA 源码](../models/step5/source) 同目录 |
| [tests](../tests) 与 [examples](../examples) | CPU 回放、GPU 验证、端到端探测与可选的 llm-d 部署 |

计算容器在启动时选择一个运行时。原生路径只校验上游文件。所有优化配方均在当前容器的可写层应用校验过的差异。切换模型需从原镜像创建新容器。

## 架构与标识

- 当前实现的[中文图](assets/serving-stack-zh.svg)和[英文图](assets/serving-stack-en.svg)展示模型适配、引擎启动与优化路径。
- 启动与部署图提供[中文](assets/deployment-zh.svg)和[英文](assets/deployment-en.svg)版本，说明自动匹配和多机服务拓扑。
- [独立图标](assets/icon.svg)适合方形头像。横向字标按背景选择[浅色背景版](assets/wordmark.svg)或[深色背景版](assets/wordmark-dark.svg)。
