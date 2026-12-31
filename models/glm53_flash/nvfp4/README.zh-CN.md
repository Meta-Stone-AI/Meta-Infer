# GLM Flash NVFP4 的构建顺序

[English](README.md) · [简体中文](README.zh-CN.md)

[安装器](../../../tools/flash_nvfp4.py)使用 [FP8 构建阶段](../fp8/README.zh-CN.md)的临时副本，校验输入摘要后分两步生成 NVFP4 文件。[打包程序](../../../tools/bundle_flash.py)将最终结果与原始 SGLang 基座比较，保存包含 FP8 前序改动的差异文件。启动时只需选择 NVFP4 配方。

1. [前置清单](manifest.json)包含 4 个新增 Python 模块和 9 个补丁，涉及短后缀调度、低行数 TMA、KDA 输出融合、持久权重、ReplaySSM 及贪心输出头保护。对已校验的 FP8 文件统一换行符后再应用差异。
2. [TP4 清单](../optimizations/glm53-flash-nvfp4.json)覆盖 31 个目标。两步都修改 `reduced_greedy_head.py`、`ops.py` 和 `logits_processor.py`，合计 41 个不同路径。检查中间摘要、最终摘要与 Python 语法后再安装，并保留 TP4 的 BSD 许可文件。

[TP4 配方](../profiles/glm53-flash-nvfp4.json)使用四张 SM120 GPU，最多同时处理 48 个请求，按请求分配 KDA 回放环形缓冲区。[CUDA 构建脚本](../optimizations/src/glm53_flash_nvfp4/nvfp4_collectives/build.sh)编译 PCIe 集合通信、嵌入和词表交换算子。符合条件的两阶段归约以 FP8 回传，贪心草稿图交换 Top-1 候选。

可用 SGLang 1.0.0 提交 168f85b3a1d85935da845cef2dd7fdd777329db1 的干净源码离线复核整个补丁链。在本仓库根目录运行以下命令。

```bash
METAINFER_FLASH_NVFP4_SOURCE_DIR=/path/to/sglang/python/sglang \
  python3.12 -B -m unittest discover -s tests -p test_flash_nvfp4.py -v
```

离线回放验证源码组合。算子是否实际命中取决于设备、输入形状和部署配置，详见[验证说明](../../../docs/developer-guide/validation.zh-CN.md)。
