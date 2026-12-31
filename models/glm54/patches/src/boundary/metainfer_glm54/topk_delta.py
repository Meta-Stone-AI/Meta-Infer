"""Exact TP4 transport for sorted ragged rows with optional trailing -1 slots."""

import torch
import triton
import triton.language as tl


@triton.jit
def _delta12(X, W):
    r = tl.program_id(0)
    i = tl.arange(0, 2048)
    x = X + r * 2048
    w = W + r * 3072
    cur = tl.load(x + i)
    pre = tl.load(x + i - 1, mask=i != 0, other=0)
    d = tl.where(cur < 0, 131072, cur) - tl.where(pre < 0, 131072, pre)
    esc = d >= 1023
    code = tl.minimum(d, 1023)
    tl.store(w + i, code.to(tl.uint8))
    bits = (code >> 8) << ((i % 4) * 2)
    hi = tl.sum(tl.reshape(bits, (512, 4)), 1)
    tl.store(w + 2048 + tl.arange(0, 512), hi.to(tl.uint8))
    slot = tl.cumsum(esc.to(tl.int32), 0) - 1
    extra = (w + 2560).to(tl.pointer_type(tl.int32))
    tl.store(extra + slot, d, mask=esc & (slot < 128))
    j = tl.arange(0, 128)
    tl.store(extra + j, 0, mask=j >= tl.sum(esc.to(tl.int32), 0))


@triton.jit
def _undelta12(W, X):
    r = tl.program_id(0)
    i = tl.arange(0, 2048)
    w = W + r * 3072
    lo = tl.load(w + i).to(tl.int32)
    hi = tl.load(w + 2048 + i // 4).to(tl.int32)
    code = lo | (((hi >> ((i % 4) * 2)) & 3) << 8)
    esc = code == 1023
    slot = tl.cumsum(esc.to(tl.int32), 0) - 1
    extra = (w + 2560).to(tl.pointer_type(tl.int32))
    d = tl.load(extra + slot, mask=esc & (slot < 128), other=0)
    cur = tl.cumsum(tl.where(esc, d, code), 0)
    tl.store(X + r * 2048 + i, tl.where(cur >= 131072, -1, cur))


def gather12(out, dst, ag, check=False, warps=4):
    n = dst.shape[0]
    assert n > 0 and dst.shape == (n, 2048) and out.shape == (4 * n, 2048)
    assert dst.dtype == out.dtype == torch.int32 and dst.is_contiguous() and out.is_contiguous()
    wire = dst.new_empty((n, 3072), dtype=torch.uint8)
    full = wire.new_empty((4 * n, 3072))
    _delta12[(n,)](dst, wire, num_warps=warps)
    ag(full.view(torch.int32), wire.view(torch.int32))
    _undelta12[(4 * n,)](full, out, num_warps=warps)
    if check:
        ref = torch.empty_like(out)
        ag(ref, dst)
        bad = (out != ref).sum().item()
        if bad:
            raise RuntimeError(f"GLM54 TopK12 wire mismatch {bad}/{out.numel()}")
    return wire.numel()
