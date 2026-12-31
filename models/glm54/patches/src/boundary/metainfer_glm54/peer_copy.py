"""SM120 TP4 eager prefill. Preserve the original BF16 roundtrip and group-64 INT8 wire."""

import socket
import torch
import torch.distributed as dist
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


# W and G are disjoint. Each slot holds at most 8192 * (6144 + 256) bytes.
@triton.jit
def _dest(P, i):
    return tl.multiple_of(tl.load(P + i).to(tl.pointer_type(tl.uint8)), 16)


@triton.jit
def _quant(x):
    scale = (tl.maximum(tl.max(tl.abs(x), axis=1), 1.0e-24) / 127.0).to(tl.bfloat16)
    q = libdevice.rint(x / scale.to(tl.float32)[:, None]).to(tl.int8).to(tl.uint8, bitcast=True)
    return q, scale


@triton.jit
def _push(X, P, R, rank, ORDER: tl.constexpr):
    # Rotate concurrent writers. Every remote W[source,local_row] has one producer.
    pid = tl.program_id(0)
    if ORDER == 0:
        destination = (pid // (6 * R) + rank) % 4
        row = pid // 6 % R
    else:
        destination = (pid // 6 % 4 + rank) % 4
        row = pid // 24
    start = pid % 6 * 1024
    x = tl.load(X + (destination * R + row) * 6144 + start + tl.arange(0, 1024)).to(tl.float32)
    q, s = _quant(tl.reshape(x, (16, 64)))
    w = _dest(P, destination) + (rank * R + row) * 6336
    tl.store(w + start + tl.arange(0, 1024), tl.reshape(q, (1024,)))
    tl.store(w.to(tl.pointer_type(tl.bfloat16)) + 3072 + start // 64 + tl.arange(0, 16), s)


@triton.jit
def _repack(P, Y, C, R, rank, PUSH: tl.constexpr, FAN: tl.constexpr):
    # Same CTA shape and rank order as the INT8 _unpack_sum(...,B=512,G=64).
    row = tl.program_id(0) // 12
    start = (tl.program_id(0) % 12) * 512
    if PUSH:
        w = _dest(P, rank)
    else:
        w = Y
    idx = row + tl.arange(0, 4) * R
    v = tl.load(w + idx[:, None] * 6336 + start + tl.arange(0, 512)[None, :])
    s = tl.load(
        w.to(tl.pointer_type(tl.bfloat16))
        + idx[:, None] * 3168
        + 3072
        + start // 64
        + tl.arange(0, 8)[None, :]
    )
    x = v.to(tl.int8, bitcast=True).to(tl.float32)
    y = tl.sum(tl.reshape(x, (4, 8, 64)) * s.to(tl.float32)[:, :, None], axis=0)
    q, s2 = _quant(y.to(tl.bfloat16).to(tl.float32))
    for i in tl.static_range(4 if FAN else 1):
        if FAN:
            g = _dest(P, 4 + (i + rank) % 4) + (rank * R + row) * 6336
        else:
            g = C + row * 6336
        tl.store(g + start + tl.arange(0, 512), tl.reshape(q, (512,)))
        tl.store(g.to(tl.pointer_type(tl.bfloat16)) + 3072 + start // 64 + tl.arange(0, 8), s2)


@triton.jit
def _restore(P, C, O, rank, FAN: tl.constexpr):
    if FAN:
        g = _dest(P, 4 + rank)
    else:
        g = C
    row = tl.program_id(0) // 6
    start = tl.program_id(0) % 6 * 1024
    i = tl.arange(0, 1024)
    q = tl.load(g + row * 6336 + start + i).to(tl.int8, bitcast=True).to(tl.float32)
    s = tl.load(g.to(tl.pointer_type(tl.bfloat16)) + row * 3168 + 3072 + start // 64 + tl.arange(0, 16)).to(
        tl.float32
    )
    tl.store(O + row * 6144 + start + i, tl.reshape(tl.reshape(q, (16, 64)) * s[:, None], (1024,)))


class Transport:
    """One serial TP4 worker context. IPC allocations live until worker exit."""

    def __init__(self, cpu, device, ipc=True, fanout=True):
        self.cpu, self.device = cpu, device
        self.rank = dist.get_rank(device)
        assert dist.get_world_size(device) == 4 and dist.get_rank(cpu) == self.rank
        self.done = None
        self.signal = torch.zeros(1, device="cuda", dtype=torch.int32)
        self.p = self.signal
        self.ipc = False
        if ipc:
            self.setup(fanout)

    def exchange(self, obj):
        results = [None] * 4
        dist.all_gather_object(results, obj, group=self.cpu)
        return results

    def setup(self, fanout):
        try:
            from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

            slot = 8192 * 6400
            lib = self.lib = CudaRTLibrary()
            self.alloc = lib.cudaMalloc(2 * slot if fanout else slot)
            handle = lib.cudaIpcGetMemHandle(self.alloc)
        except Exception as exc:
            print("GLM54 PC IPC setup unavailable", str(exc), flush=True)
            handle = None
        parts = self.exchange((socket.gethostname(), handle))
        if len({host for host, _ in parts}) != 1 or any(h is None for _, h in parts):
            return
        try:
            pointers = [
                self.alloc.value if i == self.rank else lib.cudaIpcOpenMemHandle(h).value
                for i, (_, h) in enumerate(parts)
            ]
            self.g_addresses = [a + slot for a in pointers] if fanout else []
            self.p = torch.tensor(
                pointers + ([a + slot for a in pointers] if fanout else []), device="cuda", dtype=torch.int64
            )
            torch.cuda.synchronize()
            success = True
        except Exception as exc:
            print("GLM54 PC IPC map unavailable", str(exc), flush=True)
            success = False
        self.ipc = all(self.exchange(success))

    def run(self, x, mode, output=None):
        if mode == "duo2":
            from metainfer_glm54.peer_exchange import run

            return run(self, x, mode, output)
        if mode in _WIRE:
            from metainfer_glm54.peer_gather import run

            return run(self, x, mode, output)
        assert mode in ("nc", "push", "stripe", "fan", "both")
        t, h = x.shape
        assert h == 6144 and 0 < t <= 8192 and t % 4 == 0 and x.is_contiguous() and x.dtype == torch.bfloat16
        assert not torch.cuda.is_current_stream_capturing()
        push = mode in ("push", "stripe", "both")
        fan = mode in ("fan", "both")
        assert self.ipc or not (push or fan)
        r = t // 4
        if self.done is not None:
            torch.cuda.current_stream().wait_event(self.done)
        if push:
            _push[(t * 6,)](x, self.p, r, self.rank, int(mode == "stripe"), num_warps=4)
            # Ordered on current stream. No remote W read until all producers have arrived.
            dist.all_reduce(self.signal, group=self.device)
            y = self.signal
        else:
            from metainfer_glm54.int8_all_reduce import pack

            compressed = pack(x, 64)
            y = torch.empty_like(compressed)
            dist.all_to_all_single(y, compressed, group=self.device)
        code = self.signal if fan else x.new_empty((r, 6336), dtype=torch.uint8)
        _repack[(r * 12,)](self.p, y, code, r, self.rank, push, fan, num_warps=4)
        if fan:
            # All W reads and G writes complete before G is read or the next W is reused.
            dist.all_reduce(self.signal, group=self.device)
            gathered = self.signal
        else:
            gathered = x.new_empty((t, 6336), dtype=torch.uint8) if push else compressed
            dist.all_gather_into_tensor(gathered, code, group=self.device)
        out = torch.empty_like(x) if output is None else output
        _restore[(t * 6,)](self.p, gathered, out, self.rank, fan, num_warps=4)
        if self.done is None:
            self.done = torch.cuda.Event()
        self.done.record()
        return out


import os

_LOSSY = {"x6", "x68", "x86"}
_WIRE = {"duo2", "a8wce", "a8", "a8w", "a8t"} | _LOSSY
_MODES = {"nc", "push", "stripe", "fan", "both"} | _WIRE
_MODE = os.getenv("METAINFER_GLM54_PEER_COPY_MODE", "off")
_MIN = int(os.getenv("METAINFER_GLM54_PEER_COPY_MIN_ROWS", "3072"))
_AUDIT = os.getenv("METAINFER_GLM54_PEER_COPY_VALIDATION_MODE", "first")


def initialize(group):
    # Do cudaMalloc and IPC registration before any PP sends/recvs are live.
    if _MODE not in _MODES or (
        _MODE in _LOSSY and os.getenv("METAINFER_GLM54_ENABLE_LOSSY_PEER_COPY") != "1"
    ):
        return
    with torch.cuda.device(group.device), torch.inference_mode(False), torch.no_grad():
        state = Transport(
            group.cpu_group,
            group.device_group,
            ipc=_MODE != "nc",
            fanout=_MODE in ("fan", "both", "duo2") or _MODE.endswith("ce"),
        )
        if _MODE != "nc" and not state.ipc:
            group._glm54_pc_disabled = True
            print("GLM54 PC unavailable, using standard collective", flush=True)
            return
        if _MODE == "duo2":
            try:
                from metainfer_glm54.peer_exchange import setup_dma

                setup_dma(state)
                ok = True
            except Exception as exc:
                print("GLM54 PC private DMA unavailable", str(exc), flush=True)
                ok = False
            if not all(state.exchange(ok)):
                group._glm54_pc_disabled = True
                print("GLM54 PC DMA unavailable, using standard collective", flush=True)
                return
            from metainfer_glm54.boundary_collectives import initialize as init_outer

            init_outer(state)
        group._glm54_pc = state
        state.checked = {}
        print("GLM54 PC ready", _MODE, group.unique_name, "rank", state.rank, flush=True)


def try_pc(group, x, scatter, gather, g, padded=False):
    """Return False before launch for a standard collective fallback. Never diverge post-launch."""
    if _MODE not in _MODES or g != 64 or x.shape[0] < _MIN or getattr(group, "_glm54_pc_disabled", False):
        return False
    from metainfer_glm54.int8_all_reduce import ar

    state = getattr(group, "_glm54_pc", None)
    if state is None:
        return False
    rows = x.shape[0]
    lossy = _MODE in _LOSSY
    seen = state.checked.get(rows, 0)
    if _AUDIT == "all" or seen < (4 if lossy else 1):
        ref = ar(x, scatter, gather, g=g)
        got = state.run(x, _MODE)
        if lossy:
            # Never call a change of codec bitwise equivalent. Reject nonfinite errors, too.
            exact = x.clone()
            dist.all_reduce(exact, group=group.device_group)

            def relative(t):
                return (got.float() - t.float()).norm() / t.float().norm().clamp_min(1e-8)

            errs = torch.stack((relative(exact), relative(ref)))
            errs.nan_to_num_(nan=float("inf"), posinf=float("inf"), neginf=float("inf"))
            dist.all_reduce(errs, op=dist.ReduceOp.MAX, group=group.device_group)
            bf, sa = errs.tolist()
            reject = not (bf < 0.06 and sa < 0.04)
            stats = ("relBF16", bf, "relSA", sa)
        else:
            bad = (ref.view(torch.int16) != got.view(torch.int16)).sum()
            dist.all_reduce(bad, op=dist.ReduceOp.MAX, group=group.device_group)
            num = int(bad.item())
            reject = bool(num)
            stats = ("diff", num)
        if seen < 4 or reject:
            print(
                "GLM54 PC",
                _MODE,
                "rank",
                group.rank_in_group,
                "rows",
                rows,
                *stats,
                "fallback",
                reject,
                flush=True,
            )
        state.checked[rows] = seen + 1
        if reject:
            group._glm54_pc_disabled = True
        x.copy_(ref if reject else got)
    else:
        if not padded and _MODE == "duo2" and getattr(group, "_glm54_ar_checks", 0) >= 4:
            from metainfer_glm54.boundary_collectives import attempt

            if attempt(state, x):
                return True
        state.run(x, _MODE, output=x)
    return True
