# Narrow copied arithmetic from frozen installed ops.py. Original source Apache-2.0.
import torch,triton
import triton.language as tl
BLK=128

@triton.jit
def _perm_quant_kernel(X, IDX, Q, S_, K: tl.constexpr, G: tl.constexpr, SS: tl.constexpr):
    row = tl.program_id(0)
    src = tl.load(IDX + row).to(tl.int64)
    cols = tl.arange(0, K)
    v = tl.load(X + src * K + cols).to(tl.float32)
    v2 = tl.reshape(v, (K // G, G))
    amax = tl.max(tl.abs(v2), axis=1)
    sc = tl.maximum(amax / 448.0, 1e-12)
    q = tl.reshape(v2 / sc[:, None], (K,)).to(tl.float8e4nv)
    tl.store(Q + row.to(tl.int64) * K + cols, q)
    tl.store(S_ + tl.arange(0, K // G) * SS + row, sc)

@triton.jit
def _cp_rs_sum_kernel(Q, S, Y, R, H: tl.constexpr, G: tl.constexpr, WS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    ss = H // G
    for s in tl.static_range(WS):
        r = s * R + row
        q = tl.load(Q + r * H + cols).to(tl.float32)
        sc = tl.load(S + r * ss + cols // G)
        acc += q * sc
    tl.store(Y + row * H + cols, acc.to(tl.bfloat16))

def _quant_block(w):
    """(N,K) bf16 -> (N,K) e4m3 with per 128x128 block scales (N//128,K//128)."""
    n, k = w.shape
    nn, nk = (n // BLK, k // BLK)
    bv = w.view(nn, BLK, nk, BLK).permute(0, 2, 1, 3).reshape(nn, nk, BLK * BLK)
    amax = bv.abs().amax(dim=2).clamp_min(1e-12).to(torch.float32)
    s = amax / 448.0
    q = (bv.to(torch.float32) / s.unsqueeze(2)).to(torch.float8_e4m3fn)
    q = q.view(nn, nk, BLK, BLK).permute(0, 2, 1, 3).reshape(n, k).contiguous()
    return (q, s)
