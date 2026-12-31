"""Experimental signed int16 expert IDs. Only for bounded physical ID maps."""

import torch
import triton
import triton.language as tl


@triton.jit
def _compact(wire, short_wire, x, s, ids, weights, PACK: tl.constexpr, FUSE: tl.constexpr):
    r = tl.program_id(0)
    row = wire + r * 588
    a = tl.arange(0, 512)
    b = tl.arange(0, 64)
    c = tl.arange(0, 8)
    if PACK:
        tl.store(row + a, tl.load(x + r * 512 + a))
        tl.store(row + 512 + b, tl.load(s + r * 64 + b))
        tl.store(short_wire + r * 1176 + 1152 + c, tl.load(ids + r * 8 + c).to(tl.int16))
        tl.store(row + 580 + c, tl.load(weights + r * 8 + c))
    else:
        tl.store(x + r * 512 + a, tl.load(row + a))
        if FUSE:
            off = (r // 128) * 8192 + b * 128 + (r % 32) * 4 + (r % 128) // 32
            tl.store(s + off, tl.load(row + 512 + b))
        else:
            tl.store(s + r * 64 + b, tl.load(row + 512 + b))
        tl.store(ids + r * 8 + c, tl.load(short_wire + r * 1176 + 1152 + c).to(tl.int32))
        tl.store(weights + r * 8 + c, tl.load(row + 580 + c))


def compact(wire, tensors, pack, fuse):
    _compact[(wire.size(0),)](
        wire.view(torch.int32),
        wire.view(torch.int16),
        *(t.view(torch.int32) for t in tensors),
        pack,
        fuse,
        num_warps=4,
    )
