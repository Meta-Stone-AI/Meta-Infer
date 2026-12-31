"""Keep the original TP shapes but exclude trailing dummy rows from EP4.

Only for the rectangular single-stream TP8 deployment. Each EP rank sends
the dummy IDs to an in-range expert outside its own 96-expert interval.
The routed output for a dummy row is discarded by the graph owner.
"""

import os, contextlib, json, time, collections
from pathlib import Path
import torch
import triton
import triton.language as tl
from sglang.srt import dsv41_schedule

MODE = int(os.environ.get("METAINFER_DSV41_LIVE", "0"))
assert MODE in (0, 1, 2)
SCOPE = None
ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
HITS = collections.Counter()
SHAPES = collections.Counter()


def register(runner, bs, num_tokens):
    if (
        not MODE
        or getattr(runner, "enable_pdmux", False)
        or runner.ragged_verify_mode
        or runner._dsv41_by_row
        or runner.dp_size != 1
        or runner.pp_size != 1
        or bs < 2
        or bs > 64
        or runner.captured_req_width not in (5, 6)
        or bs * runner.captured_req_width != num_tokens
    ):
        return
    if bs - 1 in runner.capture_bs:
        return
    if not hasattr(runner, "_dsv41_live"):
        runner._dsv41_live = {}
    if bs not in runner._dsv41_live:
        runner._dsv41_live[bs] = torch.full((1,), bs, dtype=torch.int32, device=runner.device)
    else:
        runner._dsv41_live[bs].fill_(bs)


@contextlib.contextmanager
def scope(runner, bs):
    global SCOPE
    old = SCOPE
    try:
        buf = getattr(runner, "_dsv41_live", {}).get(bs)
        SCOPE = (bs, buf, bool(runner.model_runner.is_draft_worker)) if buf is not None else None
        yield
    finally:
        SCOPE = old


@triton.jit
def _screen(IDS, OUT, N, TOTAL: tl.constexpr, PER: tl.constexpr, OTHER: tl.constexpr):
    p = tl.program_id(0) * 256 + tl.arange(0, 256)
    n = tl.load(N)
    before = tl.load(IDS + p, mask=p < TOTAL, other=0)
    after = tl.where((p >= PER * n) & (n > 0), OTHER + (p % 6), before)
    tl.store(OUT + p, after, mask=p < TOTAL)


def mask(ids, info):
    bs, buf, draft = SCOPE
    m = ids.shape[0]
    if (
        not m
        or m % bs
        or m // bs not in ((5, 6) if draft else (6,))
        or ids.ndim != 2
        or ids.shape[1] != 6
        or ids.dtype not in (torch.int32, torch.int64)
        or info.moe_ep_size != 4
        or info.moe_tp_size != 2
        or info.w13_weight.shape[0] != 96
        or not 0 <= info.moe_ep_rank < 4
    ):
        return ids
    n = ids.numel()
    out = torch.empty_like(ids, memory_format=torch.contiguous_format)
    other = 96 if info.moe_ep_rank == 0 else 0
    _screen[(triton.cdiv(n, 256),)](ids.contiguous(), out, buf, n, n // bs, other, num_warps=2)
    if MODE == 1 and torch.cuda.is_current_stream_capturing():
        SHAPES[(int(draft), bs, m)] += 1
    return out


def stage(runner, fb):
    bs = runner.bs
    buf = runner._dsv41_live.get(bs)
    if buf is None:
        return
    flag = dsv41_schedule.CONFIG["live"]
    draft = bool(runner.model_runner.is_draft_worker)
    active = (flag & (2 if draft else 1)) != 0
    actual = runner.raw_bs
    if not (
        0 < actual <= bs
        and fb.batch_size == actual
        and runner.raw_num_token == actual * runner.captured_req_width
    ):
        active = False
        actual = bs
    if active and not draft:
        # Apply to complete request blocks only.
        if not fb.forward_mode.is_target_verify() or fb.input_ids.numel() != runner.raw_num_token:
            active = False
            actual = bs
    # In diagnostics record the true live count even when skipping is off.
    buf.fill_(actual if active else -actual)
    if MODE == 1:
        HITS[(int(draft), bs, actual, flag, int(active))] += 1


def flush(rank):
    if not HITS and not SHAPES:
        return
    with (ROOT / f"live-{rank}.jsonl").open("a") as f:
        print(
            json.dumps(
                dict(
                    ts=time.time(),
                    captured=[[*k, n] for k, n in SHAPES.items()],
                    hits=[[*k, n] for k, n in HITS.items()],
                )
            ),
            file=f,
        )
    SHAPES.clear()
    HITS.clear()
