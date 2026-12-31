"""Quantized rank-major all-to-all reduce-scatter for TP4. Assumes 6144 BF16 features."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pack(X, Q, Sc, H: tl.constexpr, B: tl.constexpr, G: tl.constexpr, F: tl.constexpr):
    row = tl.program_id(0) // (H // B)
    start = (tl.program_id(0) % (H // B)) * B
    i = tl.arange(0, B)
    x = tl.load(X + row * H + start + i).to(tl.float32).reshape((B // G, G))
    amax = tl.max(tl.abs(x), axis=1)
    s = tl.maximum(amax, 1.0e-24) / (448.0 if F else 127.0)
    # Convert scale once, quantize against the stored value.
    sf = s.to(tl.bfloat16)
    y = x / sf.to(tl.float32)[:, None]
    pitch: tl.constexpr = H + H // G * 2
    if F:
        v = tl.maximum(-448.0, tl.minimum(448.0, y)).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    else:
        v = libdevice.rint(y).to(tl.int8).to(tl.uint8, bitcast=True)
    tl.store(Q + row * pitch + start + i, v.reshape((B,)))
    tl.store(Sc + row * (pitch // 2) + H // 2 + start // G + tl.arange(0, B // G), sf)


@triton.jit
def _unpack_sum(Q, Sc, Out, R, H: tl.constexpr, B: tl.constexpr, G: tl.constexpr, F: tl.constexpr):
    row = tl.program_id(0) // (H // B)
    start = (tl.program_id(0) % (H // B)) * B
    pitch: tl.constexpr = H + H // G * 2
    i = tl.arange(0, B)
    idx = row + tl.arange(0, 4) * R
    v = tl.load(Q + idx[:, None] * pitch + start + i[None, :])
    s = tl.load(Sc + idx[:, None] * (pitch // 2) + H // 2 + start // G + tl.arange(0, B // G)[None, :])
    if F:
        x = v.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    else:
        x = v.to(tl.int8, bitcast=True).to(tl.float32)
    y = tl.sum(x.reshape((4, B // G, G)) * s.to(tl.float32)[:, :, None], axis=0)
    tl.store(Out + row * H + start + i, y.reshape((B,)))


def pack(x, g=64, f=False):
    t, h = x.shape
    assert h == 6144 and x.dtype == torch.bfloat16 and x.is_contiguous()
    y = x.new_empty((t, h + (h // g) * 2), dtype=torch.uint8)
    _pack[(t * h // 1024,)](x, y, y.view(torch.bfloat16), h, 1024, g, f, num_warps=4)
    return y


def reduce(y, g=64, f=False):
    r = y.shape[0] // 4
    z = y.new_empty((r, 6144), dtype=torch.bfloat16)
    _unpack_sum[(r * 6144 // 512,)](y, y.view(torch.bfloat16), z, r, 6144, 512, g, f, num_warps=4)
    return z


@triton.jit
def _deq(Q, S, Y, H: tl.constexpr, G: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) // (H // B)
    start = (tl.program_id(0) % (H // B)) * B
    pitch: tl.constexpr = H + H // G * 2
    i = tl.arange(0, B)
    v = tl.load(Q + row * pitch + start + i).to(tl.int8, bitcast=True).to(tl.float32)
    s = tl.load(S + row * (pitch // 2) + H // 2 + start // G + tl.arange(0, B // G)).to(tl.float32)
    tl.store(Y + row * H + start + i, (v.reshape((B // G, G)) * s[:, None]).reshape((B,)))


def ar(x, a2a, ag, g=64, output=None):
    assert x.shape[0] % 4 == 0
    local = pack(x, g)
    full = torch.empty_like(local)
    a2a(full, local)
    y = reduce(full, g)
    code = pack(y, g)
    ag(local, code)
    out = output if output is not None else torch.empty_like(x)
    _deq[(x.numel() // 1024,)](local, local.view(torch.bfloat16), out, 6144, g, 1024, num_warps=4)
    return out
