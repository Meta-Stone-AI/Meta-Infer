"""Opt-in capture of expert IDs for the target verify graph on TP0.

Diagnostic builds only. Do not launch with METAINFER_DSV41_ROUTES=1 for timings.
No token IDs, no scores and no activations leave the GPU via this probe.
"""

import os, time, json
from pathlib import Path
import torch
import triton
import triton.language as tl

ACTIVE = int(os.getenv("METAINFER_DSV41_ROUTES", "0"))
assert ACTIVE in (0, 1)
LAYER = -1
DEPTH = 40
LIMIT = 192
MAXM = 144
STORAGE = None
ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")


@triton.jit
def _put(
    IDS, COUNT, WIDTH, SAMPLES, ACTUAL, BOUND, M, L, R: tl.constexpr, C: tl.constexpr, PER: tl.constexpr
):
    # One CTA per launched probe, unique counter for each layer.
    pos = tl.atomic_add(COUNT + L, 1)
    token = tl.arange(0, 1024)
    active = (token < M * 6) & (pos < R)
    v = tl.load(IDS + token, mask=active, other=-1)
    base = (L * R + pos) * C * 6
    tl.store(SAMPLES + base + token, v.to(tl.int16), mask=active)
    if pos < R:
        tl.store(WIDTH + L * R + pos, M)
        if PER:
            live = tl.abs(tl.load(BOUND)) * PER
            tl.store(ACTUAL + L * R + pos, live)
        else:
            tl.store(ACTUAL + L * R + pos, M)


def observe(ids):
    global STORAGE
    assert ACTIVE and 0 <= LAYER < DEPTH and ids.ndim == 2 and ids.is_cuda
    if ids.shape[1] != 6:
        return
    m = ids.shape[0]
    if STORAGE is None:
        assert not torch.cuda.is_current_stream_capturing()
        STORAGE = (
            torch.zeros(DEPTH, device=ids.device, dtype=torch.int32),
            torch.zeros((DEPTH, LIMIT), device=ids.device, dtype=torch.int32),
            torch.full((DEPTH, LIMIT, MAXM, 6), -1, device=ids.device, dtype=torch.int16),
            torch.zeros((DEPTH, LIMIT), device=ids.device, dtype=torch.int32),
        )
    if not 1 <= m <= MAXM:
        return
    from sglang.srt import dsv41_active_rows

    bound, per = STORAGE[3], 0
    if dsv41_active_rows.SCOPE is not None:
        bs, ptr, draft = dsv41_active_rows.SCOPE
        if m == bs * 6 and not draft:
            bound, per = ptr, 6
    _put[(1,)](ids.contiguous(), *STORAGE, bound, m, LAYER, LIMIT, MAXM, per, num_warps=4)


def flush():
    if STORAGE is None:
        return
    import numpy as np

    counter, width, samples, actual = STORAGE
    total = counter.cpu().numpy()
    if not total.any():
        return
    path = ROOT / f"moe-ids-{time.time_ns()}.npz"
    # Keep data from the just-completed batch only. The following idle flush
    # resets all buffers in-place to preserve the captured tensor addresses.
    used = int(min(LIMIT, total.max()))
    w = width[:, :used].cpu().numpy()
    max_m = int(w.max())
    x = samples[:, :used, :max_m].cpu().numpy()
    np.savez(path, count=total, width=w, ids=x, live=actual[:, :used].cpu().numpy())
    with (ROOT / "moe-ids.jsonl").open("a") as f:
        print(
            json.dumps(
                dict(
                    file=path.name,
                    lo=int(total.min()),
                    hi=int(total.max()),
                    saved=used,
                    width=list(map(int, np.unique(w))),
                )
            ),
            file=f,
        )
    counter.zero_()
    width.zero_()
    samples.fill_(-1)
    actual.zero_()
    torch.cuda.synchronize()
