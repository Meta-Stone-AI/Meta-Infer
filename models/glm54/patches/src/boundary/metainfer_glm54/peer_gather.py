"""TP4 direct scatter. a8 matches the INT8 path exactly. Lossy modes require explicit opt-in."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from metainfer_glm54.peer_copy import _dest, _quant, _restore


@triton.jit
def _store6(w, t, x):
    # One exceptional lane per group is carried as BF16 with its sign.
    # 63 denotes this lane; codes 0..62 are signed -31..31 with bias 31.
    ix = tl.argmax(tl.abs(x), axis=1)
    big = tl.arange(0, 64)[None, :] == ix[:, None]
    peak = tl.sum(tl.where(big, x, 0.0), axis=1).to(tl.bfloat16)
    z = tl.where(big, 0.0, x)
    s = (tl.maximum(tl.max(tl.abs(z), axis=1), 1.0e-24) / 31.0).to(tl.bfloat16)
    q = libdevice.rint(z / s.to(tl.float32)[:, None]).to(tl.int32) + 31
    codes = tl.where(big, 63, tl.maximum(0, tl.minimum(62, q)))
    ev, od = tl.split(tl.reshape(codes, (128, 2, 2)))
    a, c = tl.split(ev)
    b, d = tl.split(od)
    wire = w + t * 384 + tl.arange(0, 128)
    tl.store(wire, (a | ((d & 3) << 6)).to(tl.uint8))
    tl.store(wire + 128, (b | (((d >> 2) & 3) << 6)).to(tl.uint8))
    tl.store(wire + 256, (c | ((d >> 4) << 6)).to(tl.uint8))
    meta = w.to(tl.pointer_type(tl.bfloat16)) + 2304 + t * 16 + tl.arange(0, 16)
    tl.store(meta, tl.reshape(tl.join(s, peak), (16,)))


@triton.jit
def _read6(w, t, R, N: tl.constexpr):
    rr = tl.arange(0, N)[:, None]
    wire = w + rr * R * 4992 + t * 384 + tl.arange(0, 128)[None, :]
    a = tl.load(wire).to(tl.int32)
    b = tl.load(wire + 128).to(tl.int32)
    c = tl.load(wire + 256).to(tl.int32)
    d = (a >> 6) | ((b >> 6) << 2) | ((c >> 6) << 4)
    codes = tl.reshape(tl.join(tl.join(a & 63, c & 63), tl.join(b & 63, d)), (N, 8, 64))
    meta = w.to(tl.pointer_type(tl.bfloat16)) + rr * R * 2496 + 2304 + t * 16 + tl.arange(0, 16)[None, :]
    s, peak = tl.split(tl.reshape(tl.load(meta), (N, 8, 2)))
    return tl.where(
        codes == 63,
        peak.to(tl.float32)[:, :, None],
        (codes - 31).to(tl.float32) * s.to(tl.float32)[:, :, None],
    )


@triton.jit
def _push_wire(X, P, R, rank, SIX: tl.constexpr, B: tl.constexpr, ORDER: tl.constexpr):
    # Aligned 128B packets, grouped by rotated peer on the PCIe switch.
    pid = tl.program_id(0)
    T: tl.constexpr = 6144 // B
    u = pid // T
    if ORDER == 0:
        dest = (u // R + rank) % 4
        row = u % R
    else:
        dest = (u % 4 + rank) % 4
        row = u // 4
    t = pid % T
    x = tl.load(X + (dest * R + row) * 6144 + t * B + tl.arange(0, B)).to(tl.float32)
    w = _dest(P, dest)
    if SIX:
        _store6(w + (rank * R + row) * 4992, t, tl.reshape(x, (8, 64)))
    else:
        y = w + (rank * R + row) * 6400
        q, s = _quant(tl.reshape(x, (B // 64, 64)))
        tl.store(y + t * B + tl.arange(0, B), tl.reshape(q, (B,)))
        tl.store(y.to(tl.pointer_type(tl.bfloat16)) + 3072 + t * (B // 64) + tl.arange(0, B // 64), s)


@triton.jit
def _convert_wire(P, C, R, rank, IN6: tl.constexpr, OUT6: tl.constexpr, CE: tl.constexpr):
    row = tl.program_id(0) // 12
    t = tl.program_id(0) % 12
    w = _dest(P, rank)
    if IN6:
        x = _read6(w + row * 4992, t, R, 4)
    else:
        idx = row + tl.arange(0, 4) * R
        v = tl.load(w + idx[:, None] * 6400 + t * 512 + tl.arange(0, 512)[None, :])
        s = tl.load(
            w.to(tl.pointer_type(tl.bfloat16)) + idx[:, None] * 3200 + 3072 + t * 8 + tl.arange(0, 8)[None, :]
        )
        x = tl.reshape(v.to(tl.int8, bitcast=True).to(tl.float32), (4, 8, 64)) * s.to(tl.float32)[:, :, None]
    reduced = tl.sum(x, axis=0).to(tl.bfloat16).to(tl.float32)
    if CE:
        out = _dest(P, 4 + rank)
        row_out = row + rank * R
    else:
        out = C
        row_out = row
    if OUT6:
        _store6(out + row_out * 4992, t, reduced)
    else:
        q, s2 = _quant(reduced)
        tl.store(out + row_out * 6336 + t * 512 + tl.arange(0, 512), tl.reshape(q, (512,)))
        tl.store(out.to(tl.pointer_type(tl.bfloat16)) + row_out * 3168 + 3072 + t * 8 + tl.arange(0, 8), s2)


@triton.jit
def _decode_wire(P, C, Y, rank, CE: tl.constexpr):
    row = tl.program_id(0) // 12
    t = tl.program_id(0) % 12
    if CE:
        base = _dest(P, 4 + rank)
    else:
        base = C
    x = _read6(base + row * 4992, t, 1, 1)
    tl.store(Y + row * 6144 + t * 512 + tl.arange(0, 512), tl.reshape(x, (512,)))


def _copy_gather(pc, nbytes):
    # Local G is ready in this stream. Three 1:1 DMA transfer rounds.
    # Prior W barrier protects previous G reads from these writes.
    if not hasattr(pc, "memcpy"):
        import ctypes as ct

        copy = pc.lib.lib.cudaMemcpyAsync
        copy.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_void_p]
        copy.restype = ct.c_int
        pc.memcpy = copy
    addresses = pc.g_addresses
    rank = pc.rank
    stream = torch.cuda.current_stream().cuda_stream
    offset = rank * nbytes
    src = addresses[rank] + offset
    for delta in (1, 2, 3):
        dest = addresses[(rank + delta) % 4] + offset
        pc.lib.CUDART_CHECK(pc.memcpy(dest, src, nbytes, 4, stream))
    # Complete every G write (and W read) before G read or W reuse.
    dist.all_reduce(pc.signal, group=pc.device)


def run(pc, x, mode, output=None):
    ce = mode.endswith("ce")
    if ce:
        assert len(pc.g_addresses) == 4
        mode = mode[:-2]
    assert pc.ipc and mode in ("a8", "a8w", "a8t", "x6", "x68", "x86")
    rows = x.shape[0]
    assert x.shape == (rows, 6144) and 0 < rows <= 8192 and rows % 4 == 0
    assert x.is_contiguous() and x.is_cuda and x.dtype == torch.bfloat16
    assert not torch.cuda.is_current_stream_capturing()
    in6 = mode in ("x6", "x68")
    out6 = mode in ("x6", "x86")
    r = rows // 4
    if pc.done is not None:
        torch.cuda.current_stream().wait_event(pc.done)
    b = 512 if in6 else (1024 if mode == "a8t" else 2048)
    _push_wire[(rows * (6144 // b),)](x, pc.p, r, pc.rank, in6, b, 0, num_warps=8 if mode == "a8w" else 4)
    dist.all_reduce(pc.signal, group=pc.device)
    pitch = 4992 if out6 else 6336
    code = pc.signal if ce else x.new_empty((r, pitch), dtype=torch.uint8)
    _convert_wire[(r * 12,)](pc.p, code, r, pc.rank, in6, out6, ce, num_warps=4)
    if ce:
        _copy_gather(pc, r * pitch)
        gathered = pc.signal
    else:
        gathered = code.new_empty((rows, pitch))
        dist.all_gather_into_tensor(gathered, code, group=pc.device)
    out = torch.empty_like(x) if output is None else output
    if out6:
        _decode_wire[(rows * 12,)](pc.p, gathered, out, pc.rank, ce, num_warps=4)
    else:
        _restore[(rows * 6,)](pc.p, gathered, out, pc.rank, ce, num_warps=4)
    if pc.done is None:
        pc.done = torch.cuda.Event()
    pc.done.record()
    return out
