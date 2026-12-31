# 模型包

[English](README.md) · [简体中文](README.zh-CN.md)

每个模型包在 `__init__.py` 声明一个 `MODEL` 或包含多个变体的 `MODELS`。启动器根据部署 ID 读取包内的 `profiles/<id>.json`。构建时，当前镜像可用的配方会放到 `/app/profiles/`。

| 模型 | 主要入口 |
| --- | --- |
| HY4 | [角色配方](hy4/profiles/hy4.json) · [补丁](hy4/patches/manifest.json) |
| HY4.1 Flash NVFP4 | [角色配方](hy41_flash/profiles/hy41-flash.json) · [补丁](hy41_flash/patches/manifest.json) |
| GLM-5.3 | [角色配方](glm53/profiles/glm53.json) · [补丁](glm53/patches/manifest.json) |
| GLM-5.4 NVFP4 | [角色配方](glm54/profiles/glm54-nvfp4.json) · [运行时来源](glm54/base.lock) · [首尾段](glm54/patches/boundary.json) · [循环段](glm54/patches/loop.json) · [解码](glm54/patches/decode.json) · [三机示例](../examples/glm54.sh) |
| DeepSeek V4.1 Flash | [配方](deepseek/profiles/dsv41-flash.json) · [补丁](deepseek/patches/manifest.json) |
| GLM-5.3 Flash | [FP8](glm53_flash/fp8/README.zh-CN.md) · [NVFP4](glm53_flash/nvfp4/README.zh-CN.md) |
| Step5 | [角色计划](step5/plan.py) · [预编译](step5/precompile.py) · [构建](step5/build.py) · [预热](step5/warmup.py) |

`hy41-flash` 使用 `RadixArk/Hy4.1-flash-NVFP4` 原始权重。早期 HY4 Flash 也使用 `HYV4FlashForConditionalGeneration` 架构。为区分两者，[匹配规则](hy41_flash/__init__.py)还要求 `dfly_mtp_fusion=fuse012`、`dfly_enable_logit_correction=true` 和 `dfly_block_size=8`。权重还需要启用锚点采样、关闭隐藏状态修正并提供七个 logit 修正槽位。保留原始配置，由[部署配方](hy41_flash/profiles/hy41-flash.json)设置五个位置的验证窗口。

[GLM-5.4 权重签名](glm54/__init__.py)要求 `GlmLoopForConditionalGeneration` 和 `model_type=glm_loop`。[匹配规则](detection.py)还会检查 `quantization_config` 中的 `quant_method=modelopt_mixed` 和 `quant_algo=MIXED_PRECISION`。请保留 `text_config` 中的 `num_hidden_layers=78` 和 `hidden_size=6144`。权重中的首段 26 层、中段 28 层和末段 24 层各计一次。中段循环两次，因此每次前向共执行 106 层。详见[各段分工](../docs/deployment/serving.zh-CN.md#glm54)。

## 新增使用基础 SGLang 的模型

在 `models/demo/__init__.py` 声明部署 ID、角色和算子依赖。只导入声明所需的轻量模块，避免在列举模型时加载 GPU 库。

```python
from models import Model

MODEL = Model("demo", None, None, None, ("standalone",), ())
```

在 `models/demo/profiles/demo.json` 定义配方。

```json
{
  "release": "demo",
  "roles": {
    "standalone": {
      "port": 30000,
      "gpus": 1,
      "options": {"--tp-size": ["1"]},
      "env": {}
    }
  }
}
```

从仓库根目录执行以下命令。构建只接收 Git 已跟踪的文件，新增包维护自己的构建输入清单。环境变量索引是生成文档，提交前用 `make docs-update` 刷新。

```bash
git add models/demo
python3 tools/build_context.py --write
git add models/demo/build_inputs.txt
python3 -m metainfer --model demo --dry-run
bash tools/build_public.sh --base
```

预填充和解码需要不同实现时，在模型定义中声明 `role_overlays=("prefill", "decode")`，并为每个角色提供 `patches/<role>/manifest.json`。角色补丁与公共补丁的目标文件不能重叠。每个角色使用独立的新容器，确保补丁基于预期的基础文件应用。参见 [HY4.1 Flash](hy41_flash/__init__.py)。

如果基础引擎需要补丁，可在包内加入 `patches/manifest.json`，格式参见 [DeepSeek 清单](deepseek/patches/manifest.json)。同一包的基础模型变体共用补丁，构建时在临时目录验证每个步骤的输入、补丁与输出摘要，运行时只在选中该模型的容器中应用。不要把权重、私钥或本机缓存放入包内。

可选的 `signature` 用来识别权重配置，`worker_plan` 和 `before_worker` 分别定制启动参数和启动前准备。新 CUDA 工具链、不同上游引擎或新的多机拓扑仍需相应的构建阶段和验证。现有 HY4 和 GLM-5.3 使用共同的预填充与解码运行时，Step5 在该运行时上叠加固定版本的预览源码。GLM Flash 按 FP8、NVFP4 顺序构建，两者分别保留相对共享基座的差异。各包的 `optimizations/` 保存模型专用补丁或历史镜像的重放输入，`shared:` 指向[公共优化文件](../patches/common/optimizations)。
