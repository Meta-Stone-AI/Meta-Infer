"""SM120 TP4 prefill. Each 1024 values travel with eight FP32 scales.

AllReduce = quantized ReduceScatter + quantized AllGather. The owner
combines in FP32 and packs directly; no intermediate BF16 round trip.
NCCL transports opaque bytes, never sums E4M3 bytes or scales.
"""

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _encode(x, Q, S, row):
    scale = tl.maximum(tl.max(tl.abs(x), 1), 1.0e-20) / 448.0
    q = (x / scale[:, None]).to(tl.float8e4nv)
    tl.store(Q + row * 1056 + tl.arange(0, 1024), tl.reshape(q, (1024,)))
    tl.store(S + row * 264 + 256 + tl.arange(0, 8), scale)


@triton.jit
def _decode(Q, S, row):
    q = tl.load(Q + row * 1056 + tl.arange(0, 1024))
    s = tl.load(S + row * 264 + 256 + tl.arange(0, 8))
    return tl.reshape(q.to(tl.float32), (8, 128)) * s[:, None]


@triton.jit
def _pack(X, Q, S):
    row = tl.program_id(0)
    x = tl.load(X + row * 1024 + tl.arange(0, 1024))
    _encode(tl.reshape(x.to(tl.float32), (8, 128)), Q, S, row)


@triton.jit
def _combine(Q, S, Y, SY, N, PACK: tl.constexpr):
    row = tl.program_id(0)
    v = tl.zeros((8, 128), tl.float32)
    for j in tl.static_range(4):
        v += _decode(Q, S, row + j * N)
    if PACK:
        _encode(v, Y, SY, row)
    else:
        tl.store(Y + row * 1024 + tl.arange(0, 1024), tl.reshape(v, (1024,)))


@triton.jit
def _unpack(Q, S, Y, N, INTERLEAVE: tl.constexpr):
    row = tl.program_id(0)
    src = row
    if INTERLEAVE:
        token = row // 3
        src = ((token % 4) * N + token // 4) * 3 + row % 3
    v = _decode(Q, S, src)
    tl.store(Y + row * 1024 + tl.arange(0, 1024), tl.reshape(v, (1024,)))


def _views(p):
    return p.view(torch.float8_e4m3fn), p.view(torch.float32)


def _packet(x):
    n = x.numel() // 1024
    p = x.new_empty((n, 1056), dtype=torch.uint8)
    _pack[(n,)](x, *_views(p))
    return p


def _validate(x, group):
    assert dist.get_world_size(group) == 4
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2 and x.is_contiguous()
    assert 0 < x.numel() < 2**28 and x.shape[1] % 1024 == 0


def _gather(part, packet, y, group, interleave):
    dist.all_gather_into_tensor(packet, part, group=group)
    _unpack[(packet.size(0),)](*_views(packet), y, y.size(0) // 4, interleave)
    return y


def gather_fp8(x, group, interleave=False):
    _validate(x, group)
    if interleave:
        assert x.size(1) == 3072
    local = _packet(x)
    joined = local.new_empty((4 * local.size(0), 1056))
    return _gather(local, joined, x.new_empty((4 * x.size(0), x.size(1))), group, interleave)


def _scatter(x, group, replicate):
    _validate(x, group)
    assert x.size(0) % 4 == 0
    packet = _packet(x)
    other = torch.empty_like(packet)
    dist.all_to_all_single(other, packet, group=group)
    n = packet.size(0) // 4
    if not replicate:
        y = x.new_empty((x.size(0) // 4, x.size(1)))
        _combine[(n,)](*_views(other), y, y, n, False)
        return y
    part = packet.new_empty((n, 1056))
    _combine[(n,)](*_views(other), *_views(part), n, True)
    return _gather(part, packet, torch.empty_like(x), group, False)


def reduce_scatter_fp8(x, group):
    return _scatter(x, group, False)


def all_reduce_fp8(x, group):
    return _scatter(x, group, True)
