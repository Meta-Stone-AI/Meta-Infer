# HY4 和 GLM-5.3 的目标模型缓存布局

[English](kv-cache-layout.md) · [简体中文](kv-cache-layout.zh-CN.md)

[文档导航](../README.zh-CN.md)

[布局实现](../../mi_runtime/layout.py)只依赖 Python 标准库。启动计划用 `layout_for` 校验模型、角色、主 KV 行宽、页大小和 DCP 组大小。引擎适配器可以用同一接口核对分配结果、传输元数据和读取地址。当前 GPU 内存池和 Mooncake 仍执行原有实现，下面的参考映射适用于 CPU 对照，不能替代线上跨机验证。

|模型|每行主 KV|每卡主 KV 的物理页|每卡 index-K|传输方式|
|---|---:|---:|---|---|
|HY4|432 字节|64 行|完整副本|协商复制布局后分别发键与缩放因子|
|GLM-5.3|464 字节|64 行|完整副本|按 DSA 状态发送未命中的整页后缀|

预填充把计算分给 CP4，交接时使用完整的源行号，因此源页表的 DCP 宽度为 1。解码时四个 rank 共享一张逻辑页表。每个页号覆盖 256 个逻辑 token，每卡保存其中 64 行主 KV，轮流承担相邻 token。查询分工与索引存储相互独立，HY4 的查询行并行也需要完整索引。当前接口只覆盖两款模型的目标缓存，草稿池、索引压缩及其他模型需单独定义。

## 从逻辑 token 到字节地址

令 `p` 为分配器返回的物理页号，`i` 为页内逻辑位置，`w` 为 DCP 组大小。全局槽号为 `g = p * 64 * w + i`。每层的地址均从对应缓存区起算。

- 主 KV 在 `g % w` 号 rank 上，行号为 `g // w`。读取非本地行会报错。
- 每个 rank 的索引都用完整的 `g`。第 `g // 64` 个索引页先放 64 个 128 字节的 FP8 键，再放 64 个 4 字节的缩放因子，每页共 8448 字节。用压缩后的主 KV 行号读取索引会造成错位。
- 例如解码页表为 `[8, 2]`，第 255 个 token（从 0 计）归 rank 3，主 KV 行号 575。四个 rank 都从第 35 个索引页的第 63 个槽读键。下一个 token 归 rank 0，主 KV 行号 128，索引回到第 8 页的第 0 个槽。不能假设页号连续。

## 接入适配器

```python
from mi_runtime.layout import layout_for

p = layout_for('glm53', 'prefill', kv_bytes=464)
d = layout_for('glm53', 'decode', kv_bytes=464, page_size=64, dcp_size=4)
src = p.bind(257, [3, 5, 7, 1, 6], kv_capacity=8 * 64 * 464, index_capacity=8 * 8448)
dst = d.bind(257, [8, 2], kv_capacity=9 * 64 * 464, index_capacity=36 * 8448)
d.validate_peer(kv_page_bytes=64 * 464, index_page_bytes=8448,
                index_replicated=True, index_transfer='pages')
for rank in range(4):
    copies = list(dst.transfer_from(src, rank, cached=256))
    assert len(copies) == (2 if rank == 0 else 1)
    key, scale = dst.index(256, rank)
    assert key.offset == 8 * 8448 and scale.offset == key.offset + 8192
```

1. 将当前请求的有效页号按逻辑顺序传给 `bind`。容量取每卡每层实际可用字节数，包含保留的零号页。按最高物理页号检查两块缓存的边界。这里核对页表，不申请或回收显存。
2. 用对端实际申明的页字节数、索引分布与发送方式调用 `validate_peer`。对 HY4 需要核对复制标志以及没有压缩的行号。GLM-5.3 的整页路径由适配器按 DSA 状态转换为 `pages`，此处参数表示已归一化的语义。
3. `transfer_from` 接受完整源、目标页表和已提交的缓存前缀长度。部分命中时只发送后缀，前缀长度必须对齐 256 token。不对齐时由分配器先处理共享页，避免覆盖仍在使用的前缀。全命中返回空计划。最后一页未填满时，GLM-5.3 发送完整索引页，读取仍限制在请求有效长度内。HY4 只列出有效索引行。
4. 逐 rank 比对传输后的主 KV 行、索引键和缩放因子。引擎可合并相邻传输，参考计划只定义地址和内容，无需沿用其调用次数或发送顺序。

## GLM-5.3 的跨机缓存传输

DCP4 将主 KV 按 token 分片。GLM-5.3 的 DSA index-K 在每个解码 rank 保存完整副本，传输使用解码端未命中的整页后缀。HY4 保留自己的布局协商。变更布局时先核对读、写双方与地址映射，避免重复发送或漏发。[index_transfer.py](../../tests/index_transfer.py) 用模拟传输检查实际安装的发送逻辑，覆盖 256、16K 命中 15616 及百万 token 输入。上线前还需真实跨机复测，检查可见答案、接受率和缓存命中数。

## 验证

```bash
python3 -B -m unittest discover -s tests -p 'test_layout.py' -v
```

[测试](../../tests/test_layout.py)在 CPU 上给每个 token 写入独立标记，用四份独立缓冲区核对 519 个 token 的地址与字节，覆盖非连续页、部分前缀命中、七个 token 的末页、非法容量和错误协商。真实部署仍需比较每个接收 rank 上的数据，并在长输入和高前缀命中请求中核对检索结果。
