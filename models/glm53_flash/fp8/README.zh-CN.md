# GLM Flash FP8 源码构建

[English](README.md) · [简体中文](README.zh-CN.md)

以 SGLang v1.0.0 的公开提交 `168f85b3a1d85935da845cef2dd7fdd777329db1` 为起点。此目录中的补丁由 Meta-Infer 团队修改的 SGLang 文件生成，沿用仓库根目录的 Apache-2.0 许可与 NOTICE。

| 文件 | 变更目的 |
|---|---|
| tilelang_kernel.py | 调整 DSA 分块和线程数 |
| kda.py | 让 Q、K 归一化直接读取带步幅的卷积结果，减少连续化拷贝 |
| mhc.py | 在 split-K 输出下标中显式写出行号，使 TileLang 能检查并行写入是否落在不同的行 |
| fused_moe_triton_kernels.py | 用 FP8 数据和分组缩放因子表示专家中间结果 |
| cp_decode_attn_tp.py | 注册 GLM Flash 的上下文并行布局 |
| glm5_next.py | 将解码端注意力并行上下文限定在适用层 |

[构建程序](../../../tools/flash_fp8.py)将这六份补丁和[十二个发布目标](../optimizations/glm53-flash-fp8.json)一起校验。两个整文件替换目标直接使用 [original.json](original.json) 中的公开上游摘要，其余新增文件要求原位置为空。任何未识别的旧版本均会中止构建。

在仓库根目录执行离线回放。环境变量指向未修改的上游包目录。

```bash
METAINFER_FLASH_FP8_SOURCE_DIR=/checkout/python/sglang python3 -B -m unittest discover -s tests -p test_flash_fp8.py
```
