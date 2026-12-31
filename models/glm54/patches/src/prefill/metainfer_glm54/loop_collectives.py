"""loop CP8 eager only. Preserve the SG FP8 local-route and INT8 RS payloads."""

import ctypes as ct
import os, socket
import torch
import torch.distributed as d
import triton
import triton.language as tl
from metainfer_glm54.int8_reduce_scatter import _pack
from metainfer_glm54.fp8_all_gather import encode

# Each group has two windows; bank rotation permits back-to-back calls.
# The next transfer's post-write barrier completes after all earlier reads.
BANK = 8192 * 6656


@triton.jit
def _ptr(P):
    return tl.multiple_of(tl.load(P).to(tl.pointer_type(tl.uint8)), 16)


@triton.jit
def _decode(P, Y, W, I, E, R, K: tl.constexpr, EXTRA: tl.constexpr, IPC: tl.constexpr, PAIR: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // 6
    t = pid % 6
    if PAIR:
        rank = row // R
        src = (rank % 4 * 2 + rank // 4) * R + row % R
    else:
        src = row
    if IPC:
        base = _ptr(P)
    else:
        base = P
    pitch: tl.constexpr = 6528 + K * (12 if EXTRA else 8)
    p = base + src * pitch
    ix = tl.arange(0, 1024)
    q = tl.load(p + t * 1024 + ix).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    s = tl.load(p.to(tl.pointer_type(tl.float32)) + 1536 + t * 16 + tl.arange(0, 16))
    result = tl.reshape(q, (16, 64)) * s[:, None]
    tl.store(Y + row * 6144 + t * 1024 + ix, tl.reshape(result, (1024,)))
    if t == 0:
        idx = tl.arange(0, K)
        m = p.to(tl.pointer_type(tl.int32)) + 1632
        tl.store(W + row * K + idx, tl.load(m + idx).to(tl.float32, bitcast=True))
        tl.store(I + row * K + idx, tl.load(m + K + idx))
        if EXTRA:
            tl.store(E + row * K + idx, tl.load(m + 2 * K + idx))


@triton.jit
def _reduce(P, Out, R):
    # Same CTA layout, reduction order, FP32 multiplies as int8_reduce_scatter._unpack_sum.
    row = tl.program_id(0) // 12
    t = tl.program_id(0) % 12
    p = _ptr(P)
    idx = row + tl.arange(0, 8) * R
    v = tl.load(p + idx[:, None] * 6336 + t * 512 + tl.arange(0, 512)[None, :])
    s = tl.load(
        p.to(tl.pointer_type(tl.bfloat16)) + idx[:, None] * 3168 + 3072 + t * 8 + tl.arange(0, 8)[None, :]
    )
    x = v.to(tl.int8, bitcast=True).to(tl.float32)
    y = tl.sum(tl.reshape(x, (8, 8, 64)) * s.to(tl.float32)[:, :, None], axis=0)
    tl.store(Out + row * 6144 + t * 512 + tl.arange(0, 512), tl.reshape(y, (512,)))


class Mid:
    def share(self, x):
        out = [None] * 8
        d.all_gather_object(out, x, group=self.cpu)
        return out

    def __init__(self, cpu, pg):
        self.cpu, self.pg = cpu, pg
        self.rank = d.get_rank(pg)
        assert d.get_world_size(pg) == 8 and d.get_rank(cpu) == self.rank
        self.local = self.full = False
        self.done = None
        self.sig = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.checked = set()
        self.disabled = set()
        self.slot = 0
        try:
            from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

            lib = self.lib = CudaRTLibrary()
            self.alloc = lib.cudaMalloc(BANK * 2)
            handle = lib.cudaIpcGetMemHandle(self.alloc)
            create = lib.lib.cudaStreamCreateWithFlags
            create.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint]
            create.restype = ct.c_int
            private = ct.c_void_p()
            lib.CUDART_CHECK(create(ct.byref(private), 1))
            self.dma = torch.cuda.ExternalStream(private.value, device=torch.cuda.current_device())
            copy = lib.lib.cudaMemcpyAsync
            copy.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_void_p]
            copy.restype = ct.c_int
            self.copy = copy
            self.ptrs = torch.tensor(
                [self.alloc.value, self.alloc.value + BANK], device="cuda", dtype=torch.int64
            )
            torch.cuda.synchronize()
        except Exception as exc:
            print("GLM54 mid setup unavailable", exc, flush=True)
            handle = None
        peers = self.share((socket.gethostname(), handle, torch.cuda.current_device()))
        if len({h for h, _, _ in peers}) != 1 or any(v is None for _, v, _ in peers):
            return
        self.address = {self.rank: self.alloc.value}
        for far in (False, True):
            try:
                for i, (_, h, device) in enumerate(peers):
                    if i == self.rank or ((i ^ self.rank) >= 4) != far:
                        continue
                    if not torch.cuda.can_device_access_peer(torch.cuda.current_device(), device):
                        raise RuntimeError(f"peer unavailable {i}")
                    self.address[i] = lib.cudaIpcOpenMemHandle(h).value
                if far:
                    self.peers = torch.tensor(
                        [self.address[i] for i in range(8)], device="cuda", dtype=torch.int64
                    )
                    torch.cuda.synchronize()
                ok = True
            except Exception as exc:
                print("GLM54 mid IPC unavailable", far, exc, flush=True)
                ok = False
            if not all(self.share(ok)):
                return
            if far:
                self.full = True
            else:
                self.local = True

    def start(self):
        stream = torch.cuda.current_stream()
        if self.done is not None:
            stream.wait_event(self.done)
        self.slot ^= 1
        self.base = self.slot * BANK
        return stream

    def ptr(self):
        return self.ptrs[self.slot :]

    def put(self, dst, offset, src, n, stream):
        self.lib.CUDART_CHECK(
            self.copy(self.address[dst] + self.base + offset, src, n, 4, stream.cuda_stream)
        )

    def barrier(self):
        d.all_reduce(self.sig, group=self.pg)

    def finish(self):
        if self.done is None:
            self.done = torch.cuda.Event()
        self.done.record()

    def ag(self, x, tw, ti, pk, mode):
        assert mode in ("fuse", "pair", "xor", "ring", "hybrid", "dual", "cycle", "bridge")
        assert not torch.cuda.is_current_stream_capturing()
        r = x.shape[0]
        assert (
            r <= 1024
            and tw.shape == ti.shape == (r, 8)
            and tw.dtype == torch.float32
            and ti.dtype == torch.int32
        )
        fields = [
            encode(x.contiguous(), 64),
            tw.contiguous().view(torch.uint8),
            ti.contiguous().view(torch.uint8),
        ]
        if pk is not None:
            assert pk.dtype == torch.int32 and pk.shape == ti.shape
            fields.append(pk.contiguous().view(torch.uint8))
        q = torch.cat(fields, dim=1)
        n = q.numel()
        stream = self.start()
        rank = self.rank
        pair = mode in ("pair", "xor", "hybrid", "dual", "cycle", "bridge")
        if mode == "fuse":
            p = q.new_empty((8 * r, q.shape[1]))
            d.all_gather_into_tensor(p, q, group=self.pg)
        else:
            assert self.full or (self.local and mode == "hybrid")
            if pair:
                off = (rank % 4) * 2 * n
                ix = off + (rank // 4) * n
                if mode == "bridge":
                    from metainfer_glm54.split_collectives import distribute

                    distribute(self, q, n, ix, stream)
                elif mode == "dual":
                    for delta in (4, 2) if rank % 2 == 0 else (2, 4):
                        self.put(rank ^ delta, ix, q.data_ptr(), n, stream)
                elif mode == "cycle":
                    # GF(4): j = i + 3(i + step). Every local image gets
                    # three local destinations and one cross-socket partner.
                    for step in range(4):
                        delta = (4, 3, 1, 2)[rank % 4 ^ step]
                        self.put(rank ^ delta, ix, q.data_ptr(), n, stream)
                elif mode == "hybrid":
                    split = [r if i == (rank ^ 4) else 0 for i in range(8)]
                    other = torch.empty_like(q)
                    d.all_to_all_single(other, q, split, split, group=self.pg)
                    self.put(rank, off + (1 - rank // 4) * n, other.data_ptr(), n, stream)
                else:
                    self.put(rank ^ 4, ix, q.data_ptr(), n, stream)
                if mode != "bridge":
                    self.put(rank, ix, q.data_ptr(), n, stream)
                self.barrier()
                base = self.address[rank] + self.base
                if mode == "dual":
                    partner = off + (1 - rank // 4) * n
                    self.put(rank ^ 2, partner, base + partner, n, stream)
                    for delta in (1, 3):
                        self.put(rank ^ delta, off, base + off, 2 * n, stream)
                elif mode in ("cycle", "bridge"):
                    partner = off + (1 - rank // 4) * n
                    for delta in (1, 2, 3):
                        self.put(rank ^ delta, partner, base + partner, n, stream)
                elif mode == "xor":
                    self.put(rank ^ 1, off, base + off, 2 * n, stream)
                    self.barrier()
                    block = rank % 4 // 2 * 4 * n
                    self.put(rank ^ 2, block, base + block, 4 * n, stream)
                else:
                    for delta in (1, 2, 3):
                        self.put(rank ^ delta, off, base + off, 2 * n, stream)
            else:
                for delta in (4, 1, 5, 2, 6, 3, 7, 0):
                    self.put(rank ^ delta, rank * n, q.data_ptr(), n, stream)
            self.barrier()
            p = self.ptr()
        y = x.new_empty((8 * r, 6144))
        wt = tw.new_empty((8 * r, 8))
        ids = ti.new_empty((8 * r, 8))
        extra = torch.empty_like(ids) if pk is not None else None
        _decode[(8 * r * 6,)](
            p,
            y,
            wt,
            ids,
            extra if extra is not None else ids,
            r,
            8,
            pk is not None,
            mode != "fuse",
            pair,
            num_warps=4,
        )
        self.finish()
        return y, wt, ids, extra

    def rs(self, x, mode):
        assert self.full and mode in ("burst", "mix", "skew", "plain", "split", "split4")
        assert not torch.cuda.is_current_stream_capturing()
        stream = self.start()
        rank = self.rank
        r = x.shape[0] // 8
        assert x.shape == (8 * r, 6144) and r <= 1024 and x.is_contiguous() and x.dtype == torch.bfloat16
        if mode in ("split", "split4"):
            from metainfer_glm54.split_collectives import scatter

            scatter(self, x, mode, stream)
        else:
            c = x.new_empty((8 * r, 6336), dtype=torch.uint8)
            n = r * 6336
            if mode == "plain":
                _pack[(8 * r * 3,)](x, c, c.view(torch.bfloat16), 6144, 2048, 64, False, num_warps=8)
            order = (4, 5, 6, 7, 1, 2, 3, 0) if mode == "burst" else (4, 1, 5, 2, 6, 3, 7, 0)
            if mode == "skew" and rank % 2:
                order = (2, 5, 1, 4, 0, 7, 3, 6)
            for delta in order:
                dst = rank ^ delta
                if mode != "plain":
                    y = c[dst * r : (dst + 1) * r]
                    _pack[(r * 3,)](
                        x[dst * r : (dst + 1) * r],
                        y,
                        y.view(torch.bfloat16),
                        6144,
                        2048,
                        64,
                        False,
                        num_warps=8,
                    )
                    self.dma.wait_stream(stream)
                self.put(dst, rank * n, c.data_ptr() + dst * n, n, stream if mode == "plain" else self.dma)
            pending = getattr(self, "lookahead", None)
            if pending is not None:
                self.lookahead = None
                job = pending()
                if mode == "skew" and job is not None:
                    job.start()
            if mode != "plain":
                stream.wait_stream(self.dma)
        self.barrier()
        out = x.new_empty((r, 6144))
        _reduce[(r * 12,)](self.ptr(), out, r, num_warps=4)
        self.finish()
        return out


AG_MODE = os.getenv("METAINFER_GLM54_LOOP_ALL_GATHER_MODE", "off")
RS_MODE = os.getenv("METAINFER_GLM54_LOOP_REDUCE_SCATTER_MODE", "off")
AUDIT = os.getenv("METAINFER_GLM54_LOOP_VALIDATION_MODE", "first")
MIN_ROWS = int(os.getenv("METAINFER_GLM54_LOOP_COLLECTIVE_MIN_ROWS", "3072"))


def initialize(group):
    if AG_MODE == "off" and RS_MODE == "off":
        return
    with torch.cuda.device(group.device), torch.inference_mode(False), torch.no_grad():
        state = Mid(group.cpu_group, group.device_group)
        group._glm54_mid = state
        print(
            "GLM54 mid ready",
            group.unique_name,
            "rank",
            state.rank,
            "local",
            state.local,
            "full",
            state.full,
            "ag",
            AG_MODE,
            "rs",
            RS_MODE,
            flush=True,
        )


def _checked(state, key, ref, candidate):
    kind = key[0]
    if AUDIT != "all" and key in state.checked:
        return candidate()
    target = ref()
    value = candidate()
    diffs = [
        (y.view(torch.uint8) != t.view(torch.uint8)).sum() for y, t in zip(value, target) if t is not None
    ]
    err = torch.stack(diffs).sum()
    d.all_reduce(err, op=d.ReduceOp.MAX, group=state.pg)
    count = int(err.item())
    if count or key not in state.checked:
        print("GLM54 mid", key, "rank", state.rank, "byte_diff", count, "fallback", bool(count), flush=True)
    state.checked.add(key)
    if count:
        state.disabled.add(kind)
        return target
    return value


def maybe_ag(group, x, tw, ti, pk, ref):
    state = getattr(group, "_glm54_mid", None)
    if (
        state is None
        or "ag" in state.disabled
        or AG_MODE == "off"
        or x.ndim != 2
        or x.shape[1] != 6144
        or not MIN_ROWS <= 8 * x.shape[0] <= 8192
        or x.dtype != torch.bfloat16
        or tw.shape != ti.shape
        or tw.shape != (len(x), 8)
        or tw.dtype != torch.float32
        or ti.dtype != torch.int32
        or (pk is not None and (pk.dtype != torch.int32 or pk.shape != ti.shape))
        or torch.compiler.is_compiling()
        or torch.cuda.is_current_stream_capturing()
    ):
        return ref()
    if not (
        AG_MODE == "fuse"
        or (AG_MODE == "hybrid" and state.local)
        or (AG_MODE in ("pair", "xor", "ring", "dual", "cycle", "bridge") and state.full)
    ):
        return ref()
    key = ("ag", AG_MODE, len(x), pk is not None)
    return _checked(state, key, ref, lambda: state.ag(x, tw, ti, pk, AG_MODE))


def maybe_rs(group, x, g, ref):
    state = getattr(group, "_glm54_mid", None)
    if (
        state is None
        or not state.full
        or "rs" in state.disabled
        or g != 64
        or RS_MODE not in ("mix", "skew", "burst", "plain", "split", "split4")
        or len(x) < MIN_ROWS
    ):
        return ref()
    key = ("rs", RS_MODE, len(x))
    return _checked(state, key, lambda: (ref(),), lambda: (state.rs(x, RS_MODE),))[0]
