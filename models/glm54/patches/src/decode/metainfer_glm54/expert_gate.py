"""SM120 D shared expert gate/up. Preserve the original per-token and per-output-channel FP8 scales."""

import torch, triton, triton.language as tl


@triton.jit
def _gate(
    X,
    W,
    P,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    S: tl.constexpr,
):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.program_id(2) * (K // S) + tl.arange(0, BK)
    a = tl.zeros((BM, BN), tl.float32)
    for t in range(0, K // S, BK):
        x = tl.load(X + i[:, None] * K + (k[None, :] + t), mask=i[:, None] < M, other=0.0)
        w = tl.load(W + j[:, None] * K + (k[None, :] + t))
        a = tl.dot(x, tl.trans(w), a, out_dtype=tl.float32)
    tl.store(P + (tl.program_id(2) * M + i[:, None]) * N + j[None, :], a, mask=i[:, None] < M)


@triton.jit
def _ep(
    P, A, B, Y, M: tl.constexpr, N: tl.constexpr, S: tl.constexpr, SCALAR: tl.constexpr, BC: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BC + tl.arange(0, BC)
    s = tl.arange(0, S)
    v = tl.load(P + (s[:, None] * M + row) * N + col[None, :])
    a = tl.load(A) if SCALAR else tl.load(A + row)
    b = tl.load(B + col)
    tl.store(Y + row * N + col, tl.sum(v, 0) * a * b)


def gate(x, w, a, b, cfg):
    m, k = x.shape
    n = w.shape[1]
    bm, bn, bk, s, warps, st = cfg
    assert k % (bk * s) == 0 and n % bn == 0 and n % 64 == 0
    assert w.t().is_contiguous() and x.is_contiguous() and a.is_contiguous() and b.is_contiguous()
    assert a.numel() in (1, m) and b.numel() == n
    p = torch.empty((s, m, n), dtype=torch.float32, device=x.device)
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _gate[(triton.cdiv(m, bm), n // bn, s)](x, w, p, m, n, k, bm, bn, bk, s, num_warps=warps, num_stages=st)
    _ep[(m, n // 64)](p, a, b, y, m, n, s, a.numel() == 1, 64, num_warps=2)
    return y
