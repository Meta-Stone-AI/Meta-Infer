# 模型扩展与验证

[English](extensions.md) · [简体中文](extensions.zh-CN.md)

[文档导航](../README.zh-CN.md)

## 注册新配方

1. 按[模型包接入指南](../../models/README.zh-CN.md)在 `models/<package>/` 下新增包。在包的 `__init__.py` 中声明 `MODEL` 或 `MODELS`，每个配方对应一份 `profiles/<id>.json`。按[命名规范](naming.zh-CN.md)选择唯一的配方 ID。[注册表](../../models/__init__.py)自动发现模型包。
2. 如需[自动识别](../../models/detection.py)，在模型包中声明能区分权重的架构、维度与量化特征。用[检测测试](../../tests/test_detection.py)覆盖可识别、未知和元数据冲突的输入，检查原生回退。
3. 对每个角色检查 `--dry-run`，然后按[验证步骤](validation.zh-CN.md)核对镜像和真实服务。需要独立运行时或编译 CUDA 扩展时，另行核对[打包路径](../reference/optimizations.zh-CN.md)和基座依赖。

## 文件与运行时

| 层 | 责任 |
|---|---|
| metainfer/serving.py | serve_plan 接收请求并生成启动计划。在线 HTTP 和流式输出由引擎及网关提供 |
| models/&lt;package&gt; | 模型声明角色、KV 行宽、投机算法与窗口，配置文件保存当前部署参数 |
| engine/sglang | 将配置翻译成命令并提供启动检查。上游源码由基础镜像提供 |
| mi_runtime | 在新进程启动前设置模型、角色和隔离的编译缓存，按模型加载算子 |
| kernels | 注意力、MoE、通信、量化、KV 和投机解码实现。operators.json 将上游入口链接到同一实现 |
| patches | common 保存共享补丁。模型专用补丁分别在 [HY4](../../models/hy4/patches) 和 [GLM-5.3](../../models/glm53/patches) 包内。构建时校验输入和产物摘要 |

HY4 和 GLM-5.3 均使用 /sgl-workspace/sglang/python/sglang 和同一份 FlashInfer。启动器通过 exec 设置 METAINFER_MODEL 和 METAINFER_ROLE，模块导入时选择实现，进程内禁止切换。HY4 使用 432 字节 KV 和 DFLY block size 5，GLM-5.3 使用 464 字节 KV 和 EAGLE 3 步、窗口 4。两套 CUDA 编译名和缓存目录分开。更新上游时要复核冲突文件，更新受影响的共享或模型专用清单，并重新验证两套模型的预填充和解码角色。

## 接入后续引擎

在 engine 下添加实现 Adapter.plan 和 Adapter.check 的模块，在 engine.select 注册并在模型配置指定 engine。plan 接收模型契约、部署配置与运行环境，返回 argv、env 和资源信息。先用 serve_plan 的 adapters 参数注入测试实现。新后端需要自行翻译现有 SGLang 参数，并接通对应的张量布局、通信、图捕获和调度。当前部分算子仍依赖 SGLang 内部类型。切换前要逐项验证数值、长上下文、服务协议和 SLO。

HY4.1 Flash、DeepSeek 和两个 GLM Flash 配方共用同一基座。各配方分别维护差异文件和摘要。自研引擎尚未实现。

## 同一基座的四种配方

```bash
IMAGE=metainfer:single-p1 bash tools/build_public.sh --base
docker run --rm metainfer:single-p1 --model dsv41-flash --trust-remote-code --dry-run
IMAGE=metainfer:single-p1 HOST_IP=192.0.2.10 bash examples/hy41_flash.sh prefill --dry-run
python3.12 -B -m unittest discover -s tests
```

HY4 与 GLM-5.3 共用框架文件。HY4.1 Flash 与 DeepSeek V4.1 Flash 基于相同的上游提交，分别维护独立的补丁清单。启动器选定模型后在容器可写层应用差异，保留原生 FlashInfer 的路径和编译选项。每个容器只激活一个模型。不要把宿主机源码挂到容器的引擎安装目录。切换模型请创建新容器。启用权重目录中的代码前先审查来源。

启动前校验角色、页大小、DCP 宽度和 KV 行宽。[缓存布局](../reference/kv-cache-layout.zh-CN.md)给出页表、索引及传输的参考实现。引擎保留调度、缓存所有权和通信队列。独立执行器可以用 `mi_runtime.cache.bind_writer` 直接调用打包写入算子，传入目标张量、全局槽号、潜变量和 RoPE。当前只覆盖主 KV 写入。

```bash
docker run --rm --gpus 1 --network none -v "$PWD/tests/gpu:/test:ro" \
  --entrypoint /opt/sglang/bin/python3 metainfer:single-p1 /test/kv_writer.py
```

该检查在一张卡上依次生成四个 rank 的结果，逐字节对照完整行。跨机传输和模型端到端质量需要分别验收。

## 检查 GLM-5.4 运行时

使用 `--all` 或 `--flash` 构建。针对[单独锁定的 SGLang 包](../getting-started/dependencies.zh-CN.md)回放 GLM-5.4 补丁。将 GLM-5.4 的依赖与共享引擎路径分开。用[三机示例](../deployment/serving.zh-CN.md#glm54)分别预览两台预填充主机、解码端和 Router 的启动计划，逐个在独立容器中检查。再用同一份完整镜像分别创建新容器，验证其他配方和原生 SGLang 的激活。

## 测试两个 GLM Flash 配方

[两套 Flash 配方](../reference/glm53-flash.zh-CN.md)分阶段构建。最终镜像共享一份引擎，启动时按所选配方的清单校验并应用差异。切换配方时请创建新容器。需要同时部署 Step5 时，使用 `--all` 并将标签改为 `metainfer:all`。

```bash
bash tools/build_public.sh --flash

docker run --rm --gpus all metainfer:compat-p1 --model glm53-flash-fp8 \
  --numa 0,0,0,0,2,2,2,2 --check
```

NUMA 参数按实际拓扑设置。验证步骤依次为构建摘要、命令行解析、权重加载、正确性请求及固定负载性能回归。单测通过仅表示已覆盖的接口满足约定。
