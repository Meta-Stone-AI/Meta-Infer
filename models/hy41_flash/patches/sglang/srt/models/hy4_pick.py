"""DFLY draft top-1. Preserve exact FP32 scores and first-index tie breaking."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pick_tile(L, V, I, N: tl.constexpr, T: tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    j = block * T + tl.arange(0, T)
    x = tl.load(L + row * N + j, j < N, -float("inf"))
    v, i = tl.max(x, 0, return_indices=True, return_indices_tie_break_left=True)
    p = row * tl.num_programs(1) + block
    tl.store(V + p, v)
    tl.store(I + p, i + block * T)


@triton.jit
def _pick_packet(V, I, P, START: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, 64)
    v = tl.load(V + r * B + j, j < B, -float("inf"))
    best, i = tl.max(v, 0, return_indices=True, return_indices_tie_break_left=True)
    glob = tl.load(I + r * B + i) + START
    tl.store(P + 2 * r, best.to(tl.int32, bitcast=True))
    tl.store(P + 2 * r + 1, glob)


@triton.jit
def _pick_global(P, OUT, M: tl.constexpr):
    r = tl.arange(0, 64)
    x = tl.load(P + 2 * r, r < M, 0).to(tl.float32, bitcast=True)
    idx = tl.load(P + 2 * r + 1, r < M, 0)
    for j in tl.static_range(1, 4):
        y = tl.load(P + 2 * (M * j + r), r < M, 0).to(tl.float32, bitcast=True)
        ii = tl.load(P + 2 * (M * j + r) + 1, r < M, 0)
        idx = tl.where(y > x, ii, idx)
        x = tl.maximum(x, y)
    tl.store(OUT + r, idx, r < M)


def pick(logits, start, group):
    m, n = logits.shape
    b = triton.cdiv(n, 512)
    v = logits.new_empty((m, b))
    i = logits.new_empty((m, b), dtype=torch.int32)
    p = i.new_empty((m * 2,))
    a = i.new_empty((m * 8,))
    out = i.new_empty((m,), dtype=torch.int64)
    _pick_tile[(m, b)](logits, v, i, n, 512, num_warps=2)
    _pick_packet[(m,)](v, i, p, start, b, num_warps=1)
    group.all_gather_into_tensor(a, p)
    _pick_global[(1,)](a, out, m, num_warps=1)
    return out
