"""Single-sequence IndexPool prefill. Stage pooled K once per logits block.
Layouts and accumulation match the base _logits_rows_kernel. Do not reorder top-k.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _stage_pool_keys(
    K, Pages, Pos, T, S, R, PageStride, NumPages, PAGE: tl.constexpr, TILE: tl.constexpr, FP: tl.constexpr
):
    g = tl.program_id(0) * TILE + tl.arange(0, TILE)
    d = tl.arange(0, 128)
    # No host sync. The largest live position also handles padded or ragged tails.
    last = tl.load(Pos)
    live = g < last // 4
    page = tl.load(Pages + tl.minimum(g // 16, NumPages - 1), mask=live, other=0).to(tl.int64)
    slot = page * 64 + g % 16 * 4
    row = slot % PAGE
    base = K + slot // PAGE * PageStride
    k = tl.load(base[:, None] + row[:, None] * 128 + d[None, :], mask=live[:, None], other=0).to(
        tl.float8e4nv, bitcast=True
    )
    scale = tl.load((base + 128 * PAGE + row * 4).to(tl.pointer_type(tl.float32)), mask=live, other=0.0)
    tl.store(S + g, scale)
    if not FP:
        k = k.to(tl.bfloat16)
    tl.store(T + g[:, None] * 128 + d[None, :], k)


@triton.jit
def _pool_dense_scores(
    Q, W, T, S, Pos, Out, R, G, BR: tl.constexpr, BG: tl.constexpr, FP: tl.constexpr, SWAP: tl.constexpr
):
    b = tl.program_id(1 if SWAP else 0)
    a = tl.program_id(0 if SWAP else 1)
    rr = b * BR + tl.arange(0, BR)
    rq = b * (BR * 16) + tl.arange(0, BR * 16)
    g = a * BG + tl.arange(0, BG)
    d = tl.arange(0, 128)
    p = tl.load(Pos + rr)
    q = tl.load(Q + rq[:, None] * 128 + d[None, :])
    k = tl.load(T + g[:, None] * 128 + d[None, :])
    w = tl.load(W + rq)
    s = tl.load(S + g)
    if not FP:
        q = q.to(tl.bfloat16)
    z = tl.dot(q, tl.trans(k), max_num_imprecise_acc=0)
    z = tl.maximum(z, 0.0) * w[:, None]
    logits = tl.sum(z.reshape(BR, 16, BG), axis=1) * s[None, :]
    logits = tl.where(g[None, :] < p[:, None] // 4, logits, -float("inf"))
    tl.store(Out + rr[:, None] * G + g[None, :], logits)


def packed(q, w, pages, batch, pos, buf, page_size, groups, cfg):
    br, bg, nw, fp, swap = cfg
    rows = q.shape[0]
    assert rows % br == 0 and groups % 128 == 0 and rows * groups < 2**31
    t = torch.empty((groups, 128), device=q.device, dtype=q.dtype if fp else torch.bfloat16)
    s = torch.empty(groups, device=q.device, dtype=torch.float32)
    out = torch.empty((rows, groups), device=q.device, dtype=torch.float32)
    _stage_pool_keys[(groups // 64,)](
        buf, pages, pos.amax(), t, s, rows, buf.stride(0), pages.shape[1], page_size, 64, fp
    )
    grid = (groups // bg, rows // br) if swap else (rows // br, groups // bg)
    _pool_dense_scores[grid](q, w, t, s, pos, out, rows, groups, br, bg, fp, swap, num_warps=nw)
    return out
