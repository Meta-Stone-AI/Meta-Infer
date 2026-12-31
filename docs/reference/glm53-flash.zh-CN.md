# GLM-5.3 Flash 运行时兼容性

[English](glm53-flash.md) · [简体中文](glm53-flash.zh-CN.md)

[文档导航](../README.zh-CN.md)

两个单机配方都使用 EAGLE，每次验证四个位置。运行 `bash tools/build_public.sh --all` 构建包含全部配方的镜像。无需 Step5 时可使用 `--flash`。

[构建流程](../../docker/Dockerfile.full)使用 [SGLang v1.0.0 的同一镜像摘要](../../base.lock)生成三个临时环境。共享基座保留上游文件，[FP8 阶段](../../models/glm53_flash/fp8/README.zh-CN.md)应用 TP8 补丁，[NVFP4 阶段](../../models/glm53_flash/nvfp4/README.zh-CN.md)在此基础上应用 TP4 补丁并编译三个 CUDA 动态库。

[打包程序](../../tools/bundle_flash.py)分别比较两个阶段的文件与原始基座。最终镜像在 `/runtimes/shared` 中保留一份引擎，另为每个配方保存差异文件和 `/runtimes/<profile>/files.json`。启动时，[激活程序](../../metainfer/overlay.py)检查文件摘要，在当前容器的可写层应用所选配方的差异。NVFP4 清单已包含继承的 FP8 改动，无需先激活 FP8。每个容器只激活一个配方。

| 配方 | 必须保留的能力 | 依赖核对 |
|---|---|---|
| [FP8](../../models/glm53_flash/profiles/glm53-flash-fp8.json) | TP8、CP8，KDA Owner、FP8 AllGather 和 ReduceScatter、SM12x MoE | [12 个目标](../../models/glm53_flash/optimizations/glm53-flash-fp8.json)，包含定制 Python 启动钩子和专家计算实现 |
| [NVFP4](../../models/glm53_flash/profiles/glm53-flash-nvfp4.json) | 每副本 TP4、CP4，线性回放、FP4 KV 读写、NVFP4 草稿专家缓存 | [31 个目标](../../models/glm53_flash/optimizations/glm53-flash-nvfp4.json)，包含一条两步补丁链以及定制基座中的 reduced 模块 |

## 配方版本

| 配方 | 配方中的发布标识 | 基线日期 |
| --- | --- | --- |
| FP8，TP8 | `glm53-flash-optimized-r1` | 2026-11-08 |
| NVFP4，双 TP4 | `glm53-flash-tp4-nvfp4-comm-fp8-r1` | 2026-12-21 |

日期对应原始部署配方。两套配方都使用 SGLang v1.0.0。NVFP4 使用按请求分配的 KDA 环形回放缓冲区。四卡 NVFP4 集合通信在适用的归约路径上以 FP8 回传，每副本最多接收 48 个活动请求。比较性能时，请保持副本布局、缓存策略和通信路径一致。

## 检查候选源码

在仓库根目录执行。将路径替换成待核查的 SGLang Python 包目录。

```bash
python3 tools/glmflash_check.py --model glm53-flash-fp8 --source /checkout/python/sglang
python3 tools/glmflash_check.py --model glm53-flash-nvfp4 --source /checkout/python/sglang
```

此命令检查候选目录能否直接应用发布补丁。原始上游尚未应用前序补丁，且包目录不包含 FP8 的 .pth 钩子和 NVFP4 的 reduced 模块。树外目标标记为 external 并返回 1。

## 校验构建结果

使用两个完整解包目录，将 `INPUT_ROOT` 指向应用发布补丁前的文件系统根目录，将 `OUTPUT_ROOT` 指向应用后的根目录。配方的差异目录只包含部分文件，无法单独用于此项检查。

```bash
model=glm53-flash-nvfp4
python3 tools/glmflash_check.py --model "$model" --root "${INPUT_ROOT:?}"
python3 tools/glmflash_check.py --model "$model" --root "${OUTPUT_ROOT:?}" --verify
```

第一步检查能否接收补丁，第二步要求所有目标文件已经达到发布摘要，并核查关键开关在实现中的位置。工具全程只读。清单不在默认目录时传入 `--optimizations`。检查失败应复核基座或完成移植，禁止绕过摘要校验。

使用 `IMAGE=metainfer:all bash tests/all.sh` 在新容器中分别检查两个配方的激活结果。随后运行 [容器和 GPU 验收](../developer-guide/validation.zh-CN.md)，检查真实权重、NUMA、图回放、短请求、长上下文检索与前缀复用。NVFP4 还需分别验证两副本。摘要匹配无法证明计算路径已经在 GPU 上执行。
