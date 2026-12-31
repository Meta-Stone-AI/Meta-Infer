# 更新日志

[English](CHANGELOG.md) · [简体中文](CHANGELOG.zh-CN.md)

## 1.0.0 — 首个版本

Meta-Infer v1.0.0 面向 PCIe 互联的 NVIDIA SM120 GPU，提供八套部署配方，采用 [Apache 2.0 许可证](LICENSE)。

### 核心特性

- **长上下文推理**。在[真实 Agent 回放](README.zh-CN.md#实测表现)中，四个模型在相同根会话并发下的输出吞吐达到 SGLang v1.0.1 的 1.66–2.79 倍。评测表列出了各模型的延迟和 SLO 达标情况。
- **统一镜像** `metainfer:all` 提供 `glm53`、`glm54-nvfp4`、`step5`、`hy4`、`hy41-flash`、`glm53-flash-fp8`、`glm53-flash-nvfp4` 和 `dsv41-flash` 八套部署配方，支持 `--mode auto` 自动识别与原生 SGLang v1.0.0 回退。
- **[GLM-5.4 NVFP4](docs/deployment/serving.zh-CN.md#glm54)** 使用独立运行时，在两台八卡主机上分三段预填充，第三台八卡主机负责解码。KV 缓存采用 NVFP4，两台预填充主机同时启用主机内存缓存。
- **HY4.1 Flash NVFP4** 使用 `RadixArk/Hy4.1-flash-NVFP4`，在单机 8 张 SM120 GPU 上分离预填充与解码，采用 BF16 Engram、FP8 KV 缓存和 DFly 2.1 推测解码。
- **算子与补丁**。仓库包含 559 个补丁文件及 45 个 CUDA/C++ 源文件和头文件，覆盖注意力与索引、MoE 派发、PCIe 集合通信、KV 缓存、激活与投影融合、推测解码与图执行六类优化。
- **纯 PCIe 低比特量化通信原语**：内置 `int8_all_reduce.cu`、`nvfp4_collectives.cu`、`quantized_collectives`、`dsv41_cp_fp8_collectives` 等 FP8/NVFP4/INT8 量化通信与本地 FP32 累加实现。
- **KV 缓存与模型精度**。紧凑 KV 布局以低精度存储 NoPE，RoPE 保留 BF16。[GLM-5.3 精度评测](README.zh-CN.md#实测表现)对比了原版与通信量化感知蒸馏（QAD）模型在 12 项评测中的表现。源码包不含模型权重。
- **无卡预览与四级复现验证**：提供纯 CPU `--dry-run` 启动计划预览及 `make test` / `make replay` / `make verify` / `make smoke` 完整验证链。
