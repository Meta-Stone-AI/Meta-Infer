# 命名规范

[English](naming.md) · [简体中文](naming.zh-CN.md)

[文档首页](../README.zh-CN.md) · [环境变量表](../reference/environment-variables.zh-CN.md)

## 先确定接口归属

项目名写作 **Meta-Infer**。Python 入口是 `metainfer`，镜像中的共享算子包是 `metainfer_kernels`，共享布局与调度适配接口位于 `mi_runtime`。保留已发布的 `--model` ID、上游模型标识、第三方接口和许可证。改补丁前对照[锁定的上游版本](../getting-started/dependencies.zh-CN.md)，仅凭前缀无法判断某个选项属于谁。

| 接口 | 约定 | 示例 |
|---|---|---|
| 环境变量 | 项目前缀、大写下划线，模型专属能力带模型标识 | `METAINFER_GLM53_ENABLE_SPARSE_MLA_PREFILL` |
| CLI 与模型 ID | 小写，单词之间用连字符 | `--model-path`、`glm53-flash-fp8` |
| 模块、函数、脚本 | 小写下划线，私有实现加一个前导下划线 | `int8_all_reduce.py`、`_sparse_mla_prefill_kernel` |
| 类与常量 | 类用 PascalCase，常量用大写下划线 | `Int8AllReduce`、`ROW_BYTES` |
| 算子注册 | 项目命名空间和计算语义 | `metainfer::all_reduce_int8` |
| 文档路径 | 按读者任务分目录，页面名使用小写连字符 | `reference/kv-cache-layout.md` |

## 环境变量

- 按照 [vLLM 的项目命名空间](https://docs.vllm.ai/en/latest/configuration/env_vars/)区分自研和上游选项。自研键以 `METAINFER_` 起始。保留 NCCL、CUDA、SGLang 和 FlashInfer 原生名称。
- 对开关优先用 `ENABLE_`，枚举用 `_MODE` 或 `_BACKEND`，路径用 `_DIR` 或 `_FILE`。明确单位，例如 `_MIB`、`_MS`、`_ROWS`。区分枚举、调用间隔和布尔值。
- 数值和角色策略放在 [模型包内的 profiles](../../models/README.zh-CN.md)。新增或修改键名时更新[项目注册表](../../metainfer/env_names.py)和[类型与单位](../../tools/check_naming.py)，同时核对动态生成的键、导入时读取、子进程环境和原生模式隔离。
- 生成参考页并检查差异。参考页只从仓库读取数据，不导出运行机器的环境。

```bash
python3 -B tools/check_naming.py --write
python3 -B tools/check_naming.py
make test
```

## 算子

参考 [FlashInfer 的激活算子](https://docs.flashinfer.ai/api/activation.html)，名称优先说明执行了哪些操作。例子是 `silu_and_mul_quantize_fp8`，它返回逐行量化后的编码和尺度。只有调用者需要区分实现时才加后端或架构标记，如模块名 `sparse_mla_prefill_sm120.py`。同一计算有上游和本地分支时，可在调用点用 `custom` 标明分支。返回 `None` 的条件应写在接口说明和回退测试里。

参照 [PyTorch 扩展注册](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)，每个项目算子在 `metainfer` 命名空间中使用唯一的注册名。包装器与扩展模块分名，预编译和 JIT 共用编译设置。修改符号后逐个检查变体，尤其是通过字符串选取的分组大小。

## 文件与文档

Python 模块遵循 [PEP 8](https://peps.python.org/pep-0008/#package-and-module-names)，独立检查脚本用 `check_*.py`，可自动发现的单测用 `test_*.py`。文件名描述用途，避免作者名、内部工单、临时轮次与实验代号。更名时同步修改导入路径、补丁清单、构建输入和测试。

- [快速开始](../getting-started/quickstart.zh-CN.md)给出可运行的最短路径。部署手册记录前置条件、拓扑和检查命令，参考页维护参数语义，开发指南维护机制与验证方法。
- 以 [vLLM 文档](https://docs.vllm.ai/en/latest/)的用户与开发者分区为参考。每个主题的每种语言保留一份现行正文，保持简洁一致。
- 修改 CLI、支持矩阵和快速开始时，同步中英文入口与样例。英文页使用默认的 `.md` 路径，简体中文页使用 `.zh-CN.md`，每页提供双向切换链接。图示同时维护可编辑 SVG 和展示用 PNG。按[验证指南](validation.zh-CN.md)区分预览、导入、算子与完整集群的结果。
