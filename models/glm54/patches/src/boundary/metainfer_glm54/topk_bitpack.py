"""Lossless, rank-major TP4 gather. Inputs are slots in [-1, 2**21-2]."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack21(X, W, N, B: tl.constexpr):
    block = tl.program_id(0)
    lane = tl.arange(0, B)
    i = block * (3 * B) + lane
    j = block * (2 * B) + lane
    a = tl.load(X + i, i < N, other=-1) + 1
    b = tl.load(X + i + B, i + B < N, other=-1) + 1
    c = tl.load(X + i + 2 * B, i + 2 * B < N, other=-1) + 1
    # Keep words unsigned while shifting through the sign bit.
    u = a.to(tl.uint32) | ((c.to(tl.uint32) & 1023) << 21)
    v = b.to(tl.uint32) | ((c.to(tl.uint32) >> 10) << 21)
    tl.store(W + j, u.to(tl.int32))
    tl.store(W + j + B, v.to(tl.int32))


@triton.jit
def _unpack21(W, X, N, B: tl.constexpr):
    block = tl.program_id(0)
    rank = tl.program_id(1)
    lane = tl.arange(0, B)
    j = (rank * tl.num_programs(0) + block) * (2 * B) + lane
    i = block * (3 * B) + lane
    x = X + rank * N
    u = tl.load(W + j).to(tl.uint32)
    v = tl.load(W + j + B).to(tl.uint32)
    c = (u >> 21) | ((v >> 21) << 10)
    tl.store(x + i, (u & 2097151).to(tl.int32) - 1, i < N)
    tl.store(x + i + B, (v & 2097151).to(tl.int32) - 1, i + B < N)
    tl.store(x + i + 2 * B, c.to(tl.int32) - 1, i + 2 * B < N)


def gather21(out, dst, ag, check=False):
    n = dst.numel()
    assert n > 0 and out.numel() == 4 * n
    assert dst.dtype == out.dtype == torch.int32
    assert dst.is_contiguous() and out.is_contiguous()
    block = 256
    grid = triton.cdiv(n, 3 * block)
    wire = dst.new_empty((grid, 2 * block))
    full = dst.new_empty((4 * grid, 2 * block))
    _pack21[(grid,)](dst, wire, n, block, num_warps=4)
    ag(full, wire)
    _unpack21[(grid, 4)](full, out, n, block, num_warps=4)
    if check:
        ref = torch.empty_like(out)
        ag(ref, dst)
        bad = (out != ref).sum().item()
        if bad:
            raise RuntimeError(f"GLM54 TP4 TopK wire mismatch: {bad}/{out.numel()}")
    return wire.numel() * wire.element_size()
