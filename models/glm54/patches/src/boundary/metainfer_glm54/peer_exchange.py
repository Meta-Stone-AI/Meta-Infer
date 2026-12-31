"""Dual CE experiment. Optionally overlap remaining pack with earlier peer DMA."""

import torch
import triton
import triton.language as tl
import torch.distributed as dist
from metainfer_glm54.peer_copy import _dest, _quant, _restore
from metainfer_glm54.peer_gather import _copy_gather
from metainfer_glm54.int8_all_reduce import _pack


@triton.jit
def _combine(P, R, rank):
    pid = tl.program_id(0)
    row = pid // 12
    t = pid % 12
    w = _dest(P, rank)
    idx = row + tl.arange(0, 4) * R
    v = tl.load(w + idx[:, None] * 6336 + t * 512 + tl.arange(0, 512)[None, :])
    s = tl.load(
        w.to(tl.pointer_type(tl.bfloat16)) + idx[:, None] * 3168 + 3072 + t * 8 + tl.arange(0, 8)[None, :]
    )
    x = tl.reshape(v.to(tl.int8, bitcast=True).to(tl.float32), (4, 8, 64)) * s.to(tl.float32)[:, :, None]
    y = tl.sum(x, axis=0).to(tl.bfloat16).to(tl.float32)
    q, s2 = _quant(y)
    out = _dest(P, 4 + rank) + (rank * R + row) * 6336
    tl.store(out + t * 512 + tl.arange(0, 512), tl.reshape(q, (512,)))
    tl.store(out.to(tl.pointer_type(tl.bfloat16)) + 3072 + t * 8 + tl.arange(0, 8), s2)


def setup_dma(pc):
    # Private nonblocking stream. Never draw a stream that might alias a
    # schedule / PP communication / model stream in the c10 round-robin pool.
    # Both this stream and the IPC windows live until worker exit.
    import ctypes as ct

    create = pc.lib.lib.cudaStreamCreateWithFlags
    create.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint]
    create.restype = ct.c_int
    private = ct.c_void_p()
    pc.lib.CUDART_CHECK(create(ct.byref(private), 1))
    pc.dma = torch.cuda.ExternalStream(private.value, device=torch.cuda.current_device())
    assert pc.dma.cuda_stream == private.value
    copy = pc.lib.lib.cudaMemcpyAsync
    copy.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_void_p]
    copy.restype = ct.c_int
    pc.memcpy = copy
    pc.w_addresses = [p - 8192 * 6400 for p in pc.g_addresses]


def run(pc, x, mode, output=None):
    assert pc.ipc and mode in ("duo0", "duo1", "duo2") and len(pc.g_addresses) == 4
    rows = x.shape[0]
    assert x.shape == (rows, 6144) and 0 < rows <= 8192 and rows % 4 == 0
    assert x.is_contiguous() and x.is_cuda and x.dtype == torch.bfloat16
    assert not torch.cuda.is_current_stream_capturing()
    if not hasattr(pc, "dma"):
        setup_dma(pc)
    r = rows // 4
    main = torch.cuda.current_stream()
    if pc.done is not None:
        main.wait_event(pc.done)
    c = torch.empty((rows, 6336), device=x.device, dtype=torch.uint8)
    stream = main if mode == "duo0" else pc.dma
    b = 2048 if mode == "duo2" else 1024
    n = r * 6336
    if mode == "duo0":
        _pack[(rows * 6,)](x, c, c.view(torch.bfloat16), 6144, 1024, 64, False, num_warps=4)
    for delta in (1, 2, 3, 0):
        dst = (pc.rank + delta) % 4
        if mode != "duo0":
            y = c[dst * r : (dst + 1) * r]
            _pack[(r * (6144 // b),)](
                x[dst * r : (dst + 1) * r], y, y.view(torch.bfloat16), 6144, b, 64, False, num_warps=b // 256
            )
            stream.wait_stream(main)
        dest = pc.w_addresses[dst] + pc.rank * n
        src = c.data_ptr() + dst * n
        pc.lib.CUDART_CHECK(pc.memcpy(dest, src, n, 4, stream.cuda_stream))
    if mode != "duo0":
        main.wait_stream(stream)
    dist.all_reduce(pc.signal, group=pc.device)
    _combine[(r * 12,)](pc.p, r, pc.rank, num_warps=4)
    _copy_gather(pc, n)
    out = torch.empty_like(x) if output is None else output
    _restore[(rows * 6,)](pc.p, pc.signal, out, pc.rank, True, num_warps=4)
    if pc.done is None:
        pc.done = torch.cuda.Event()
    pc.done.record()
    return out
