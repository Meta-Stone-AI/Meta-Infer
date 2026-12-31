"""Small-M E4M3 GEMM with rowwise activation scales and FP32 accumulation."""

import torch
import triton
import triton.language as tl


@triton.jit
def _row(X, Q, S, K: tl.constexpr, B: tl.constexpr, ACT: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, B)
    p = i * (2 * K if ACT else K) + j
    a = tl.load(X + p, j < K, 0.0).to(tl.float32)
    if ACT:
        b = tl.load(X + p + K, j < K, 0.0).to(tl.float32)
        a = (a * tl.sigmoid(a) * b).to(tl.bfloat16).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(a), 0), 1.0e-12) / 448.0
    tl.store(S + i, s)
    tl.store(Q + i * K + j, a / s, j < K)


def quant(x, act=False):
    m, k = x.shape
    if act:
        k //= 2
    a = x.new_empty((m, k), dtype=torch.float8_e4m3fn)
    s = x.new_empty((m, 1), dtype=torch.float32)
    _row[(m,)](x, a, s, k, triton.next_power_of_2(k), act, num_warps=2 if act else 8)
    return a, s


@triton.jit
def _small(
    A,
    B,
    SA,
    SB,
    Y,
    RES,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    i = tl.program_id(1) * BM + tl.arange(0, BM)
    j = tl.program_id(0) * BN + tl.arange(0, BN)
    r = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for t in range(K // BK):
        a = tl.load(A + (i % M)[:, None] * K + t * BK + r[None, :])
        b = tl.load(B + j[:, None] * K + t * BK + r[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    s = tl.load(SA + i, i < M, 0.0) * tl.load(SB)
    off = i[:, None] * N + j[None, :]
    y = acc * s[:, None]
    if RES is not None:
        r = tl.load(RES + off, i[:, None] < M, 0.0)
        y = y.to(tl.bfloat16).to(tl.float32) + r.to(tl.float32)
    tl.store(Y + off, y, i[:, None] < M)


def mm(a, sa, w, c, res=None):
    b, sb = w
    m, k = a.shape
    n = b.size(0)
    bm, bn, bk, warps, stages = c
    assert b.is_contiguous() and k % bk == 0 and n % bn == 0
    y = a.new_empty((m, n), dtype=torch.bfloat16)
    _small[(n // bn, triton.cdiv(m, bm))](
        a, b, sa, sb, y, res, m, n, k, bm, bn, bk, num_warps=warps, num_stages=stages
    )
    return y


def run_shared(x, gate, down, res=None):
    m = x.size(0)
    gc = (16, 16, 128, 1, 3) if m <= 16 else (16, 32, 128, 1, 3)
    dc = (16, 64, 128, 2, 3) if m <= 16 else (32, 64, 64, 2, 3)
    g = gate.quant_method.hy4_packed(gate.weight, m)
    d = down.quant_method.hy4_packed(down.weight, m)
    v = mm(*quant(x), g, gc)
    return mm(*quant(v, True), d, dc, res)
