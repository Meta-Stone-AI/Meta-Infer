"""Exercise byte addresses on one source GPU and four receiver GPUs via PyTorch."""

import torch
from mi_runtime.layout import layout_for


def alloc(table, gpu):
    return {
        key: torch.full((capacity,), 255, device=f"cuda:{gpu}", dtype=torch.uint8)
        for key, capacity in [("kv", table.kv_capacity), ("index", table.index_capacity)]
    }


def view(tensor, span):
    return tensor.narrow(0, span.offset, span.size)


def verify(name, width):
    length = 527
    src = layout_for(name, "prefill", kv_bytes=width).bind(
        length, [9, 4, 10, 3, 1, 7, 6, 5, 2], kv_capacity=11 * 64 * width, index_capacity=11 * 8448
    )
    dst = layout_for(name, "decode", kv_bytes=width).bind(
        length, [4, 1, 3], kv_capacity=5 * 64 * width, index_capacity=20 * 8448
    )
    data = alloc(src, 0)
    for token in range(length):
        view(data["kv"], src.main(token, 0)).fill_(token % 251)
        k, scale = src.index(token, 0)
        view(data["index"], k).fill_(token % 251)
        view(data["index"], scale).fill_(token // 251)
    for cached in (0, 256, 512, length):
        for rank in range(4):
            out = alloc(dst, rank + 1)
            for buf, start, stop in dst.transfer_from(src, rank, cached=cached):
                view(out[buf], stop).copy_(view(data[buf], start))
            actual = {k: t.cpu() for k, t in out.items()}
            expected = {k: torch.full_like(t, 255) for k, t in actual.items()}
            for token in range(cached, length):
                slot = [4, 1, 3][token // 256] * 256 + token % 256
                if slot % 4 == rank:
                    start = slot // 4 * width
                    expected["kv"][start : start + width] = token % 251
                page = slot // 64 * 8448
                key = page + slot % 64 * 128
                scale = page + 8192 + slot % 64 * 4
                expected["index"][key : key + 128] = token % 251
                expected["index"][scale : scale + 4] = token // 251
            for key in expected:
                assert torch.equal(expected[key], actual[key]), (name, cached, rank, key)
        print("PASS", name, "length", length, "prefix", cached, "four receivers")


torch.set_num_threads(1)
verify("hy4", 432)
verify("glm53", 464)
