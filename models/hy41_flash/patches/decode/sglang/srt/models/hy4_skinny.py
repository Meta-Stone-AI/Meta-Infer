import os
import torch

# W5 verify rows. The original table ends at batch 12; include measured TP4 shapes through 18.
_HY4_SMALL_ROWS = (6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 84, 96)
if os.getenv("METAINFER_HY41_FLASH_NARROW_GEMM_W5", "0") == "1":
    _HY4_SMALL_ROWS += (5, 10, 20, 25, 35, 40, 50, 55) + (
        3,
        6,
        9,
        12,
        15,
        18,
        21,
        24,
        27,
        30,
        33,
        36,
        39,
        42,
        45,
        48,
        51,
        54,
        57,
        60,
        63,
        66,
        72,
        78,
        84,
        90,
        96,
    )
import triton
import triton.language as tl


@triton.jit
def _bf(
    A,
    B,
    Y,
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
    tl.store(Y + i[:, None] * N + j[None, :], acc, i[:, None] < M)


def bf(x, w, c):
    m, k = x.shape
    n = w.size(0)
    bm, bn, bk, warps, stages = c
    y = x.new_empty((m, n))
    _bf[(n // bn, triton.cdiv(m, bm))](x, w, y, m, n, k, bm, bn, bk, num_warps=warps, num_stages=stages)
    return y


_WIDE = os.getenv("METAINFER_HY41_FLASH_WIDE_NARROW_GEMM_W5", "0") == "1"


def skinny(x, w, role):
    m, k = x.shape
    n = w.size(0)
    if m not in _HY4_SMALL_ROWS and not (
        _WIDE and (m in (80, 85, 90, 95) or (m == 100 and role == "q_b_proj" and (n, k) == (2048, 1024)))
    ):
        return None
    if not (
        x.is_contiguous()
        and w.is_contiguous()
        and w.shape[1] == k
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_cuda
    ):
        return None
    if role == "latent_up" and (n, k) == (3072, 1536):
        c = (16, 64, 128, 2, 3) if m <= 16 else (32, 64, 64, 2, 3)
    elif role == "q_b_proj" and k == 1024 and n in (2048, 4096):
        if m <= 16:
            if n == 4096:
                return None
            c = (16, 32, 64, 1, 4)
        else:
            c = (32, 32, 64, 2, 3) if n == 2048 else (32, 64, 64, 2, 3)
    elif role == "dfly_down" and (n, k) == (3072, 2304):
        c = (16, 64, 128, 2, 3) if m <= 16 else (32, 64, 64, 2, 3)
    elif role == "dfly_gate" and (n, k) == (4608, 3072) and m <= 16:
        c = (16, 64, 128, 2, 3)
    else:
        return None
    return bf(x, w, c)
