"""Overlap local PCIe stores using SMs with cross-socket DMA on a distinct stream."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from metainfer_glm54.int8_reduce_scatter import _pack


@triton.jit
def _peer(A, idx):
    return tl.multiple_of(tl.load(A + idx).to(tl.pointer_type(tl.uint8)), 16)


@triton.jit
def _local_rs(A, X, R, rank, bank):
    pid = tl.program_id(0)
    row = pid // 3
    t = pid % 3
    dst = rank ^ (row // R)
    pos = row % R
    v = tl.load(X + (dst * R + pos) * 6144 + t * 2048 + tl.arange(0, 2048)).to(tl.float32)
    x = tl.reshape(v, (32, 64))
    s = (tl.maximum(tl.max(tl.abs(x), axis=1), 1e-24) / 127.0).to(tl.bfloat16)
    q = libdevice.rint(x / s.to(tl.float32)[:, None]).to(tl.int8).to(tl.uint8, bitcast=True)
    out = _peer(A, dst) + bank + (rank * R + pos) * 6336
    tl.store(out + t * 2048 + tl.arange(0, 2048), tl.reshape(q, (2048,)))
    tl.store(out.to(tl.pointer_type(tl.bfloat16)) + 3072 + t * 32 + tl.arange(0, 32), s)


@triton.jit
def _local_ag(A, X, N, rank, bank, offset):
    pid = tl.program_id(0)
    count = tl.cdiv(N, 2048)
    dst = rank ^ (pid // count)
    idx = pid % count * 2048 + tl.arange(0, 2048)
    v = tl.load(X + idx, idx < N, 0)
    out = _peer(A, dst) + bank + offset
    tl.store(out + idx, v, idx < N)


def scatter(mid, x, mode, main):
    r = len(x) // 8
    n = r * 6336
    rank = mid.rank
    q = x.new_empty((4 * r, 6336), dtype=torch.uint8)
    if mode == "split":
        begin = (rank ^ 4) // 4 * 4 * r
        _pack[(4 * r * 3,)](
            x[begin : begin + 4 * r], q, q.view(torch.bfloat16), 6144, 2048, 64, False, num_warps=8
        )
        mid.dma.wait_stream(main)
    for i in range(4):
        dst = rank ^ (4 + i)
        pos = dst % 4
        if mode == "split4":
            c = q[pos * r : (pos + 1) * r]
            _pack[(r * 3,)](
                x[dst * r : (dst + 1) * r], c, c.view(torch.bfloat16), 6144, 2048, 64, False, num_warps=8
            )
            mid.dma.wait_stream(main)
        mid.put(dst, rank * n, q.data_ptr() + pos * n, n, mid.dma)
    _local_rs[(4 * r * 3,)](mid.peers, x, r, rank, mid.base, num_warps=8)
    main.wait_stream(mid.dma)


def distribute(mid, q, n, ix, main):
    rank = mid.rank
    mid.dma.wait_stream(main)
    mid.put(rank ^ 4, ix, q.data_ptr(), n, mid.dma)
    _local_ag[(4 * triton.cdiv(n, 2048),)](mid.peers, q, n, rank, mid.base, ix, num_warps=4)
    main.wait_stream(mid.dma)
