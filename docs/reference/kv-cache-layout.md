# Target KV cache layout for HY4 and GLM-5.3

[English](kv-cache-layout.md) · [简体中文](kv-cache-layout.zh-CN.md)

[Documentation](../README.md)

The [reference implementation](../../mi_runtime/layout.py) uses only the Python standard library. The launcher calls `layout_for` to validate model, role, main KV row width, page size and DCP group size. Engine adapters can use the same API to check allocation, transfer metadata and read addresses. This CPU model leaves GPU pools and Mooncake unchanged. Validate actual transfers across nodes before deployment.

| Model | Main KV row | Physical page per GPU | Index K per GPU | Transfer |
| --- | ---: | ---: | --- | --- |
| HY4 | 432 bytes | 64 rows | Full replica | Negotiate replication, then send keys and scales separately |
| GLM-5.3 | 464 bytes | 64 rows | Full replica | Send the uncached suffix as whole DSA index pages |

Prefill distributes work over CP4 but hands off complete source row IDs, so the source page table has DCP width 1. At decode, four ranks share a logical page table. Each page covers 256 logical tokens. Consecutive tokens alternate across ranks, each of which stores 64 main KV rows. Query parallelism is independent of index storage. Even HY4 query-row parallelism requires a full index. Draft pools, compressed indices and other models need separate layouts.

## Map logical tokens to byte offsets

Let `p` be the physical page ID returned by the allocator, `i` the logical position in the page and `w` the DCP group size. The global slot is `g = p * 64 * w + i`. Each offset is relative to the corresponding cache buffer for that layer.

- Rank `g % w` owns main KV row `g // w`. Reading a nonlocal row raises an error.
- Every rank uses the full slot `g` for the index. Index page `g // 64` holds 64 FP8 keys of 128 bytes each, followed by 64 four-byte scales, for 8,448 bytes in total. Using the compressed main KV row number would read the wrong index.
- With decode page table `[8, 2]`, zero-based token 255 maps to rank 3, main KV row 575. All four ranks read slot 63 of index page 35. The next token maps to rank 0, main KV row 128 and slot 0 of index page 8. Physical pages need not be contiguous.

## Integrate an adapter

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

1. Pass active page IDs to `bind` in logical order. Supply the actual capacity in bytes per layer per rank, including reserved page zero. Check both buffers against the highest physical page ID. The API checks the page table without managing GPU memory.
2. Pass the peer's advertised page sizes, index placement and transfer mode to `validate_peer`. For HY4, verify replication and full row IDs. For GLM-5.3, the adapter normalizes the DSA whole-page mode to `pages`.
3. Give `transfer_from` both complete page tables and the committed prefix length. A partial hit transfers only the suffix and requires a 256-token-aligned prefix. The allocator must resolve shared pages first for unaligned prefixes to protect live data. A full hit returns an empty plan. For a partial last page, GLM-5.3 sends the entire index page but reads only valid positions. HY4 lists only valid index rows.
4. Compare main KV rows, index keys and scales on every receiving rank. Engines may merge adjacent transfers. The reference plan specifies addresses and content independently of call counts or ordering.

## GLM-5.3 cross-node transfers

DCP4 shards main KV by token. Each decode rank holds a full DSA index K replica and receives the uncached suffix in whole pages. HY4 negotiates its own layout. Check the address mapping at both ends after any change to avoid duplicate or missing transfers.

The [transfer test](../../tests/index_transfer.py) simulates transfers through the installed sender. It covers 256 tokens, a 16K request with 15,616 cached tokens and a million-token input. Repeat on real nodes and compare answers, acceptance rate and cache hits.

## Validate the layout

```bash
python3 -B -m unittest discover -s tests -p 'test_layout.py' -v
```

The [CPU tests](../../tests/test_layout.py) tag each token independently and check addresses and bytes for 519 tokens in four separate buffers. They cover noncontiguous pages, partial prefix hits, a seven-token final page, invalid capacities and failed negotiation. Compare the data on each receiving rank in deployment and verify retrieval for long inputs and high prefix reuse.
