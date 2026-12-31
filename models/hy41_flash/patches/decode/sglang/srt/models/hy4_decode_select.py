"""HY4-Flash W5 decode group scores and exact top-511 selection.
30-63 rows keep the checkpoint adaptation's FP8 operands and precise accumulation.
64-240 rows keep valid1's BF16 operands. Other shapes stay on the parent path.
"""

from functools import lru_cache
import torch
import triton
import triton.language as tl


@triton.jit
def _verify_score(
    Q,
    W,
    Pages,
    Batch,
    Pos,
    Buf,
    Stride,
    Out,
    Lengths,
    PageStride,
    PageCount,
    G,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    FP8: tl.constexpr,
):
    r = tl.program_id(0)
    start = tl.program_id(1)
    valid = tl.minimum(tl.maximum(tl.load(Pos + r) // 4, 0), G)
    if start == 0:
        tl.store(Lengths + r, valid)
    if start * BLOCK >= valid:
        return
    b = tl.load(Batch + r)
    d = tl.arange(0, 128)
    h = tl.arange(0, 16)
    q = tl.load(Q + (r * 16 + h[:, None]) * 128 + d[None, :])
    if not FP8:
        q = q.to(tl.bfloat16)
    w = tl.load(W + r * 16 + h)
    for tile in tl.range(start, tl.cdiv(valid, BLOCK), tl.num_programs(1), num_stages=1):
        g = tile * BLOCK + tl.arange(0, BLOCK)
        live = g < valid
        page = tl.load(Pages + b * PageStride + tl.minimum(g // 16, PageCount - 1), mask=live, other=0).to(
            tl.int64
        )
        slot = page * 64 + g % 16 * 4
        row = slot % PAGE
        base = Buf + slot // PAGE * Stride
        k = tl.load(base[:, None] + row[:, None] * 128 + d[None, :], mask=live[:, None], other=0).to(
            tl.float8e4nv, bitcast=True
        )
        if not FP8:
            k = k.to(tl.bfloat16)
        ks = tl.load((base + PAGE * 128 + row * 4).to(tl.pointer_type(tl.float32)), mask=live, other=0.0)
        if FP8:
            s = tl.dot(q, tl.trans(k), max_num_imprecise_acc=0)
        else:
            s = tl.dot(q, tl.trans(k))
        score = tl.sum(tl.maximum(s, 0.0) * w[:, None], axis=0) * ks
        tl.store(Out + r * G + g, score, mask=live)


def score(q, w, pages, batch, pos, buf, page, groups, block=128, tiles=128, warps=4, fp8=False, fill=None):
    rows = q.size(0)
    v = torch.empty((rows, groups), device=q.device, dtype=torch.float32)
    if fill is not None:
        v.fill_(fill)
    lengths = torch.empty((rows,), device=q.device, dtype=torch.int32)
    _verify_score[(rows, min(tiles, triton.cdiv(groups, block)))](
        q,
        w,
        pages,
        batch,
        pos,
        buf,
        buf.stride(0),
        v,
        lengths,
        pages.stride(0),
        pages.size(1),
        groups,
        block,
        page,
        fp8,
        num_warps=warps,
    )
    return v, lengths


def mix(q, w, pages, batch, pos, buf, page, groups):
    if q.shape[0] < 64:
        return score(q, w, pages, batch, pos, buf, page, groups, block=64, tiles=128, fp8=True)
    return score(q, w, pages, batch, pos, buf, page, groups)


@lru_cache(maxsize=1)
def kernel():
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "hy4flash_kpool_511v1",
        cuda_files=["dsa/kpool_topk_transform.cuh"],
        cuda_wrappers=[("kpool_topk_transform", "KpoolTopKTransformKernel::transform")],
        extra_cuda_cflags=["-DSGL_GROUP_TOPK=511"],
    )


def select(v, lens, k=511):
    assert k == 511 and len(v.shape) == 2 and v.dtype == torch.float32 and v.is_contiguous()
    assert lens.shape == (v.size(0),) and lens.dtype == torch.int32 and lens.is_contiguous()
    # Kpool emits a minimum of 2 raw tokens per group. Keep the signed group
    # ids (-1 for missing), then run HY4-Flash's own position/page expansion.
    dst = torch.empty((v.size(0), 2 * k), dtype=torch.int32, device=v.device)
    kernel().kpool_topk_transform(v, lens, dst, 2, None, None, None, None, None)
    ids = dst[:, ::2] >> 1
    return torch.zeros_like(ids, dtype=torch.float32), ids


def selected(q, w, pages, batch, pos, buf, page, groups, k):
    return select(*mix(q, w, pages, batch, pos, buf, page, groups), k)
