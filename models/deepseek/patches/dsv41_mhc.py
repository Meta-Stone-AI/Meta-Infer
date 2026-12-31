"""Specialize one BF16 mixing partial without re-associating the original sum."""

import torch, triton, triton.language as tl


@triton.jit
def _partial(X, W, A, Sq, M, K, N: tl.constexpr, S: tl.constexpr, BM: tl.constexpr, MODE: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    si = tl.program_id(1)
    col = tl.arange(0, 32)
    start = si * (K // S)
    acc = tl.zeros((BM, 32), tl.float32)
    sq = tl.zeros((BM,), tl.float32)
    for sub in range(0, K // S, 32):
        k = start + sub + tl.arange(0, 32)
        mk = k < start + K // S
        x = tl.load(X + row[:, None] * K + k[None, :], (row[:, None] < M) & mk[None, :], other=0).to(
            tl.float32
        )
        if MODE >= 2:
            j = si * 256 + sub + tl.arange(0, 32)
            w = tl.load(W + col[None, :] * K + j[:, None], col[None, :] < N, other=0).to(tl.float32)
        else:
            w = tl.load(W + col[None, :] * K + k[:, None], (col[None, :] < N) & mk[:, None], other=0).to(
                tl.float32
            )
        if MODE == 0 or MODE == 2:
            acc += tl.dot(x, w, input_precision="tf32x3")
        else:
            wh = tl.inline_asm_elementwise(
                "cvt.rna.tf32.f32 $0, $1;",
                constraints="=r,r",
                dtype=tl.float32,
                is_pure=True,
                pack=1,
                args=[w],
            )
            wl = w - wh
            t = tl.dot(x, wl, input_precision="tf32")
            t = tl.where(t == t, t, 0.0)
            acc += tl.dot(x, wh, t, input_precision="tf32")
        sq += tl.sum(x * x, axis=1)
    tl.store(A + (si * M + row[:, None]) * N + col[None, :], acc, (row[:, None] < M) & (col[None, :] < N))
    tl.store(Sq + si * M + row, sq, row < M)


# A change to MODE must always use a new engine. These constants are baked into graphs.
import os
import json
from pathlib import Path
from sglang.srt import dsv41_schedule

ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
MODE = int(os.environ.get("METAINFER_DSV41_HCMIX", "0"))
assert MODE in (0, 1, 2)
VERIFIED = set()
CAPTURES = set()
DECLINED = set()


def tiles(m, mode):
    # For the main shape keep the reference arithmetic and the 4-warp tile.
    # Narrow to 2 warps on larger shapes only after reduction-tree qualification.
    if mode == 2 and m >= 512:
        return 16, 2
    return (16 if m <= 2048 else 32), 4


def invoke(x, w, scale, base, rms, eps, mode):
    from sglang.kernels.ops.layernorm import mhc

    m, k = x.shape
    assert k == 20480 and w.shape == (24, k) and m > 0
    parts = x.new_empty((80, m, 24), dtype=torch.float32)
    ss = parts.new_empty((80, m))
    pre = parts.new_empty((m, 4))
    post = torch.empty_like(pre)
    comb = parts.new_empty((m, 4, 4))
    bm, nw = tiles(m, mode)
    _partial[(triton.cdiv(m, bm), 80)](x, w, parts, ss, m, k, 24, 80, bm, 2, num_warps=nw, num_stages=1)
    mhc._hc_mix_reduce_sinkhorn_kernel[(m,)](
        parts,
        ss,
        scale.float().contiguous(),
        base.float().contiguous(),
        pre,
        post,
        comb,
        m,
        1.0 / k,
        rms,
        MIX=24,
        HC=4,
        NUM_SLICES=80,
        ITERS=20,
        EPS=eps,
        num_warps=1,
    )
    return pre, post, comb


def log(d):
    rank = torch.cuda.current_device()
    with (ROOT / f"hcmix-{rank}.jsonl").open("a") as h:
        print(json.dumps(d), file=h)


def dispatch(ref, x, w, scale, base, hc, iters, rms, eps):
    if (
        not MODE
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or w.dtype != torch.float32
        or x.ndim != 2
        or hc != 4
        or iters != 20
        or x.shape[1] != 20480
        or w.shape != (24, 20480)
        or not 1 <= x.shape[0] <= 4096
        or not x.is_contiguous()
        or not w.is_contiguous()
        or torch.cuda.get_device_capability(x.device) != (12, 0)
        or x.data_ptr() % 16
        or w.data_ptr() % 16
    ):
        return ref(x, w, scale, base, hc, iters, rms, eps)
    m = x.shape[0]
    key = (m, *tiles(m, MODE))
    capture = torch.cuda.is_current_stream_capturing()
    if key in DECLINED:
        return ref(x, w, scale, base, hc, iters, rms, eps)
    if capture:
        # Do not capture a new and untested specialization, even during startup.
        if key not in VERIFIED:
            if key not in DECLINED:
                log(dict(event="skipped", key=key))
            return ref(x, w, scale, base, hc, iters, rms, eps)
        if key not in CAPTURES:
            CAPTURES.add(key)
            log(dict(event="capture", key=key))
    out = invoke(x, w, scale, base, rms, eps, MODE)
    if not capture and (key not in VERIFIED or dsv41_schedule.CONFIG["hc_verify"]):
        expected = ref(x, w, scale, base, hc, iters, rms, eps)
        diff = torch.stack(
            [(t.view(torch.int32) != u.view(torch.int32)).sum() for t, u in zip(out, expected, strict=True)]
        ).tolist()
        log(dict(event="compare", key=key, diff=diff, checked=m * 24))
        if any(diff):
            DECLINED.add(key)
            return expected
        VERIFIED.add(key)
    return out
