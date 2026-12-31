"""Eager TP4 prefill over the original group-64 INT8 buffers. All CE senders
publish readiness before any stream waits. Local waits only; no spinning CTA."""

import ctypes as ct
import torch
import torch.distributed as dist
import triton
import triton.language as tl
from metainfer_glm54.int8_all_reduce import _pack
from metainfer_glm54.peer_copy import _dest, _quant
from metainfer_glm54.peer_exchange import _combine

# The dual peer copy uses the first 8192*6336 bytes of each 8192*6400 byte G.
# Four disjoint cache lines for remote writes, a fifth as local DMA source.
FLAG = 8192 * 6400 - 4096
assert FLAG > 8192 * 6336 and FLAG + 5 * 128 <= 8192 * 6400


class Ready:
    def __init__(self, pc):
        self.pc = pc
        self.epoch = 1
        self.ok = False
        self.local = pc.g_addresses[pc.rank] + FLAG
        self.stream = pc.dma
        self.copy_only = False
        try:
            driver = ct.CDLL("libcuda.so.1")
            self.write = driver.cuStreamWriteValue32_v2
            self.wait = driver.cuStreamWaitValue32_v2
            for f in (self.write, self.wait):
                f.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_uint32, ct.c_uint]
                f.restype = ct.c_int
            for i in range(5):
                self.call(self.write, self.stream, self.local + 128 * i, 0)
            self.call(self.wait, self.stream, self.local, 0)
            self.stream.synchronize()
            ok = True
        except Exception as exc:
            print("outer local flag unavailable", exc, flush=True)
            ok = False
        if not all(pc.exchange(ok)):
            return
        try:
            for d in (1, 2, 3):
                self.signal((pc.rank + d) % 4)
            self.stream.synchronize()
            ok = True
        except Exception as exc:
            print("outer peer write unsupported, trying CE marker", exc, flush=True)
            ok = False
        if not all(pc.exchange(ok)):
            self.copy_only = True
            self.epoch = 2
            try:
                self.call(self.write, self.stream, self.local + 512, self.epoch)
                for d in (1, 2, 3):
                    self.signal((pc.rank + d) % 4)
                self.stream.synchronize()
                ok = True
            except Exception as exc:
                print("outer peer marker unavailable", exc, flush=True)
                ok = False
            if not all(pc.exchange(ok)):
                return
        try:
            for i in range(4):
                if i == pc.rank:
                    continue
                value = ct.c_uint32()
                pc.lib.cudaMemcpy(ct.byref(value), self.local + 128 * i, 4)
                assert value.value == self.epoch, (i, value.value, self.epoch)
                self.receive(i, self.stream)
            self.stream.synchronize()
            ok = True
        except Exception as exc:
            print("outer peer marker check failed", exc, flush=True)
            ok = False
        self.ok = all(pc.exchange(ok))

    @staticmethod
    def call(fn, stream, ptr, value):
        # Default flags order prior writes, wait uses cyclic GEQ.
        rc = fn(stream.cuda_stream, ptr, value, 0)
        if rc:
            raise RuntimeError(f"{fn.__name__}: CUDA {rc}")

    def signal(self, dst):
        pc = self.pc
        ptr = pc.g_addresses[dst] + FLAG + 128 * pc.rank
        if self.copy_only:
            pc.lib.CUDART_CHECK(pc.memcpy(ptr, self.local + 512, 4, 4, self.stream.cuda_stream))
        else:
            self.call(self.write, self.stream, ptr, self.epoch)

    def receive(self, src, main):
        self.call(self.wait, main, self.local + 128 * src, self.epoch)


@triton.jit
def _local(P, X, rank, R):
    pid = tl.program_id(0)
    t = pid % 3
    row = rank * R + pid // 3
    x = tl.load(X + row * 6144 + t * 2048 + tl.arange(0, 2048)).to(tl.float32)
    q, s = _quant(tl.reshape(x, (32, 64)))
    dst = _dest(P, rank) + row * 6336
    tl.store(dst + t * 2048 + tl.arange(0, 2048), tl.reshape(q, (2048,)))
    tl.store(dst.to(tl.pointer_type(tl.bfloat16)) + 3072 + t * 32 + tl.arange(0, 32), s)


@triton.jit
def _fold(P, R, rank, offset):
    pid = tl.program_id(0)
    row = pid // 12 + offset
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


@triton.jit
def _decode(P, O, rank, start):
    p = _dest(P, 4 + rank)
    row = start + tl.program_id(0) // 6
    t = tl.program_id(0) % 6
    i = tl.arange(0, 1024)
    q = tl.load(p + row * 6336 + t * 1024 + i).to(tl.int8, bitcast=True).to(tl.float32)
    s = tl.load(p.to(tl.pointer_type(tl.bfloat16)) + row * 3168 + 3072 + t * 16 + tl.arange(0, 16)).to(
        tl.float32
    )
    tl.store(O + row * 6144 + t * 1024 + i, tl.reshape(tl.reshape(q, (16, 64)) * s[:, None], (1024,)))


def run(pc, x, mode, output=None, residual=None, norm=None):
    assert pc.ipc and pc.ready.ok and mode in ("drain", "half", "quarter")
    rows = x.shape[0]
    assert x.shape == (rows, 6144) and 1536 <= rows <= 8192 and rows % 4 == 0
    assert x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16
    assert not torch.cuda.is_current_stream_capturing()
    rank = pc.rank
    r = rows // 4
    n = r * 6336
    main = torch.cuda.current_stream()
    dma = pc.dma
    if pc.done is not None:
        main.wait_event(pc.done)
    c = x.new_empty((3 * r, 6336), dtype=torch.uint8)
    for step in range(3):
        dst = (rank + step + 1) % 4
        y = c[step * r : (step + 1) * r]
        _pack[(r * 3,)](
            x[dst * r : (dst + 1) * r], y, y.view(torch.bfloat16), 6144, 2048, 64, False, num_warps=8
        )
        dma.wait_stream(main)
        pc.lib.CUDART_CHECK(pc.memcpy(pc.w_addresses[dst] + rank * n, y.data_ptr(), n, 4, dma.cuda_stream))
    _local[(r * 3,)](pc.p, x, rank, r, num_warps=8)
    main.wait_stream(dma)
    # W complete, previous G readers done. Every W read is before the
    # corresponding ready write, so W reuse below needs no global fence.
    dist.all_reduce(pc.signal, group=pc.device)
    ready = pc.ready
    ready.epoch = (ready.epoch + 1) & 0xFFFFFFFF
    cut = 0 if mode == "drain" else r // (2 if mode == "half" else 4)
    offset = rank * n
    src = pc.g_addresses[rank] + offset
    if cut:
        _fold[(cut * 12,)](pc.p, r, rank, 0, num_warps=4)
        dma.wait_stream(main)
        pc.lib.CUDART_CHECK(
            pc.memcpy(pc.g_addresses[(rank + 1) % 4] + offset, src, cut * 6336, 4, dma.cuda_stream)
        )
        _fold[((r - cut) * 12,)](pc.p, r, rank, cut, num_warps=4)
    else:
        _combine[(r * 12,)](pc.p, r, rank, num_warps=4)
    dma.wait_stream(main)
    if ready.copy_only:
        ready.call(ready.write, dma, ready.local + 512, ready.epoch)
    for delta in (1, 2, 3):
        dst = (rank + delta) % 4
        skip = cut * 6336 if delta == 1 else 0
        pc.lib.CUDART_CHECK(
            pc.memcpy(pc.g_addresses[dst] + offset + skip, src + skip, n - skip, 4, dma.cuda_stream)
        )
        ready.signal(dst)
    out = torch.empty_like(x) if output is None else output
    for delta in (0, 1, 2, 3):
        peer = (rank - delta) % 4
        if delta:
            ready.receive(peer, main)
        start = peer * r
        _decode[(r * 6,)](pc.p, out, rank, start, num_warps=4)
        if norm is not None:
            norm(out[start : start + r], residual[start : start + r])
    main.wait_stream(dma)
    if pc.done is None:
        pc.done = torch.cuda.Event()
    pc.done.record()
    return out


import os

MODE = os.getenv("METAINFER_GLM54_BOUNDARY_COLLECTIVE_MODE", "off")
NORM = os.getenv("METAINFER_GLM54_ENABLE_BOUNDARY_NORM", "0") == "1"
AUDIT = os.getenv("METAINFER_GLM54_BOUNDARY_VALIDATION_MODE", "first")


def initialize(pc):
    if MODE not in ("drain", "half", "quarter"):
        return
    pc.ready = Ready(pc)
    pc.outer_checked = set()
    pc.norm_checked = set()
    pc.request = None
    pc.outer_enabled = pc.ready.ok
    print(
        "GLM54 outer setup",
        MODE,
        "rank",
        pc.rank,
        "enabled",
        pc.outer_enabled,
        "CE mark",
        pc.ready.copy_only,
        flush=True,
    )


class Read:
    def __init__(self, state, x, residual, norm):
        self.state = state
        self.x = x
        self.res = residual
        self.norm = norm
        self.used = False

    def apply(self, x, r):
        y, v = self.norm(x, r)
        if y is not x:
            x.copy_(y)
        if v is not r:
            r.copy_(v)


def request(group, x, res, norm, read, update, quant_format, post, site="direct"):
    # No model hooks or quantized norm side outputs. The original collective
    # still decides eligibility. Unsupported cases simply do the normal read.
    if not NORM:
        return None
    pc = getattr(group, "_glm54_pc", None)
    if not getattr(pc, "outer_enabled", False) or pc.request is not None:
        return None
    if (
        quant_format
        or post is not None
        or type(read).__name__ not in ("NormReadout", "NormQuantReadout")
        or not getattr(update, "is_plain_add", False)
        or type(norm).__name__ != "RMSNorm"
        or getattr(norm, "_quant_linear", None) is not None
        or getattr(norm, "_mega_prequant_provider", None) is not None
        or getattr(norm, "_attach_mxfp8_g32", False)
        or getattr(norm, "_skip_bf16_out", False)
        or getattr(norm, "_forward_hooks", None)
        or getattr(norm, "_forward_pre_hooks", None)
        or getattr(norm, "fp32_residual", False)
        or getattr(norm, "variance_size_override", None) is not None
        or not isinstance(x, torch.Tensor)
        or not isinstance(res, torch.Tensor)
        or x.shape != res.shape
        or x.dtype != res.dtype
        or x.device != res.device
        or not res.is_contiguous()
        or x.untyped_storage().data_ptr() == res.untyped_storage().data_ptr()
    ):
        norm = None
    pc.request = Read(pc, x, res, norm)
    pc.request.site = site
    return pc.request


def attempt(pc, x):
    if not getattr(pc, "outer_enabled", False):
        return False
    req = pc.request
    # A rank-local storage alias or a different tensor wrapper can make
    # this rank ineligible for segmented normalization only. Never skip
    # a collective based on local eligibility. All ranks in a TP group
    # follow the same layer-boundary site sequence.
    site = req.site if req is not None else "standalone"
    if req is not None and (req.x is not x or req.norm is None):
        req = None
    norm = req.apply if req else None
    residual = req.res if req else None
    key = (len(x), site)
    if req and key not in pc.norm_checked and key in pc.outer_checked and AUDIT != "all":
        norm = residual = req = None
    if AUDIT == "all" or key not in pc.outer_checked:
        ref = pc.run(x, "duo2")
        if req:
            saved = residual.clone()
            norm(ref, saved)
        got = run(pc, x, MODE, residual=residual, norm=norm)
        err = (ref.view(torch.int16) != got.view(torch.int16)).sum()
        if req:
            err.add_((saved.view(torch.int16) != residual.view(torch.int16)).sum())
        dist.all_reduce(err, op=dist.ReduceOp.MAX, group=pc.device)
        bad = int(err.item())
        if bad or key not in pc.outer_checked:
            print(
                "GLM54 outer check",
                MODE,
                "rows",
                len(x),
                "site",
                site,
                "norm",
                bool(req),
                "rank",
                pc.rank,
                "diff",
                bad,
                "fallback",
                bool(bad),
                flush=True,
            )
        pc.outer_checked.add(key)
        if req:
            pc.norm_checked.add(key)
        if bad:
            pc.outer_enabled = False
            if req:
                residual.copy_(saved)
        x.copy_(ref if bad else got)
    else:
        run(pc, x, MODE, output=x, residual=residual, norm=norm)
    if req:
        req.used = True
    return True
