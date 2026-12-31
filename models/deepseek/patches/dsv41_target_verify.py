"""Exact TP8 LM-head argmax for static DSpark greedy verification.

Temperature sampling, adjusted logits, visible log probabilities and compact
verification keep the complete vocabulary. The prediction buffer is private
to the capture hook. It is never returned as a tensor of logits.
"""

import os, contextlib, time, json
from pathlib import Path
import torch
import triton
import triton.language as tl

VOCAB = 129280
MODE = int(os.getenv("METAINFER_DSV41_TARGET", "0"))
assert MODE in (0, 1, 2)
TILE = int(os.getenv("METAINFER_DSV41_TARGET_TILE", "0"))
assert TILE in (0, 512, 1024, 2048, 4096)
ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
CAPTURE = None
ARMED = False
STATS = None
EVENTS = []
HITS = {}


@triton.jit
def _ordered(x):
    raw = x.to(tl.float32).to(tl.int32, bitcast=True)
    mag = raw & 2147483647
    return tl.where(mag > 2139095040, 2147483647, tl.where(raw < 0, -mag, mag))


@triton.jit
def _peak(
    X, OUT, PART: tl.constexpr, OFFSET: tl.constexpr, V: tl.constexpr, N: tl.constexpr, W: tl.constexpr
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    i = tile * W + tl.arange(0, W)
    real = (i < PART) & (i + OFFSET < V)
    vals = tl.load(X + row * PART + i, mask=real, other=0.0)
    key = tl.where(real, _ordered(vals), -2147483647)
    high = tl.max(key, 0)
    win = tl.min(tl.where(real & (key == high), i + OFFSET, 2147483647), 0)
    p = OUT + (row * N + tile) * 2
    tl.store(p, high)
    tl.store(p + 1, win)


@triton.jit
def _merge(RECV, Y, R: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    addr = ((i // N * R + row) * N + (i % N)) * 2
    keys = tl.load(RECV + addr, mask=i < 8 * N, other=-2147483647)
    winners = tl.load(RECV + addr + 1, mask=i < 8 * N, other=2147483647)
    high = tl.max(keys, 0)
    win = tl.min(tl.where(keys == high, winners, 2147483647), 0)
    tl.store(Y + row, win.to(tl.int64))


def predict(x, group, width=TILE):
    r, p = x.shape
    assert x.is_cuda and x.is_contiguous() and x.dtype in (torch.bfloat16, torch.float32)
    assert group.world_size == 8 and 7 * p < VOCAB <= 8 * p
    if not width:
        width = 4096 if r <= 96 else 1024
    n = triton.cdiv(p, width)
    local = torch.empty((r, n, 2), device=x.device, dtype=torch.int32)
    recv = torch.empty((8 * r, n, 2), device=x.device, dtype=torch.int32)
    _peak[(n, r)](x, local, p, p * group.rank_in_group, VOCAB, n, width, num_warps=8 if width >= 4096 else 4)
    group.all_gather_into_tensor(recv, local)
    best = torch.empty((r,), dtype=torch.int64, device=x.device)
    _merge[(r,)](recv, best, r, n, triton.next_power_of_2(8 * n), num_warps=2)
    return best


def attach(worker):
    if MODE != 2 or worker._verify_epilogue.simulate_fold or worker._verify_planner.mode_value != "static":
        return
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if (
        p.tp_size != 8
        or p.dp_size != 1
        or p.pp_size != 1
        or p.enable_dp_lm_head
        or p.enable_tp_lm_head_all_to_all
        or worker.verify_num_draft_tokens != 6
        or worker._verify_epilogue is None
    ):
        return
    from sglang.srt.speculative.dspark_components.dspark_observability import resolve_enabled_components

    if resolve_enabled_components():
        return
    worker.model_runner.dsv41_target_ep = worker._verify_epilogue
    EVENTS.append(["attach", int(p.tp_rank)])


@contextlib.contextmanager
def eligible(worker, batch, fold):
    global ARMED
    old = ARMED
    try:
        ARMED = (
            bool(MODE)
            and fold
            and not batch.return_logprob
            and not batch.has_grammar
            and getattr(worker.model_runner, "dsv41_target_ep", None) is not None
            and worker._verify_planner.mode_value == "static"
        )
        yield
    finally:
        ARMED = old


@contextlib.contextmanager
def record(runner, key):
    global CAPTURE, STATS
    bs = key.size
    ep = getattr(runner.model_runner, "dsv41_target_ep", None)
    if (
        not MODE
        or ep is None
        or runner.model_runner.is_draft_worker
        or runner.ragged_verify_mode
        or runner._dsv41_by_row
        or runner.captured_req_width != 6
        or key.logits_variant is not None
        or key.variant_label is not None
        or key.attention_variant is not None
        or not 8 <= bs <= 32
        or runner.is_dllm
    ):
        yield
        return
    if MODE == 1 and STATS is None:
        STATS = torch.zeros(3, device=runner.device, dtype=torch.int64)
    assert CAPTURE is None
    try:
        CAPTURE = dict(ep=ep, bs=bs, pred=None, calls=0)
        yield
        assert CAPTURE["calls"] > 0 and CAPTURE["pred"] is None, CAPTURE["calls"]
        # Retain the LM head output from the primary graph (not warm-ups).
        # Keep it live until replay has consumed it, before any other graph.
        if not hasattr(runner, "dsv41_local_scores"):
            runner.dsv41_local_scores = {}
        runner.dsv41_local_scores[key] = CAPTURE["saved"]
        EVENTS.append(["capture", int(bs), CAPTURE["calls"]])
    finally:
        CAPTURE = None


def project(processor, head, metadata, x):
    assert CAPTURE is not None and CAPTURE["pred"] is None
    assert processor.do_tensor_parallel_all_gather and not processor.do_tensor_parallel_all_gather_dp_attn
    assert not processor.use_attn_tp_group and not processor.use_tp_lm_head_all_to_all
    assert not processor.final_logit_softcapping and processor.vocab_size == VOCAB
    assert metadata.forward_mode.is_target_verify() and not metadata.extend_return_logprob
    from sglang.srt.distributed import get_tp_group

    group = get_tp_group()
    r, p = x.shape
    assert r == CAPTURE["bs"] * 6 and p in (16160, 16384)
    assert head.shard_indices.org_vocab_start_index == p * group.rank_in_group
    assert head.shard_indices.org_vocab_end_index == min(VOCAB, p * (1 + group.rank_in_group))
    if torch.cuda.is_current_stream_capturing():
        CAPTURE["saved"] = (x, processor)
    CAPTURE["pred"] = predict(x, group).view(-1, 6)
    return MODE == 2


def consume(ep):
    assert CAPTURE["ep"] is ep and CAPTURE["pred"] is not None and ep.stride == 6
    prediction = CAPTURE["pred"]
    CAPTURE["pred"] = None
    CAPTURE["calls"] += 1
    return prediction.view(-1)


def finish(runner, fb, key, output):
    from sglang.srt import dsv41_schedule

    info = getattr(runner, "dsv41_local_scores", {}).get(key)
    if info is None:
        return output
    local, processor = info
    assert fb.forward_mode.is_target_verify() and (output.next_token_logits is None) == (MODE == 2)
    can_greedy = ARMED and dsv41_schedule.CONFIG["target"] and not getattr(fb, "return_logprob", False)
    from sglang.srt import dsv41_verify_rows

    if dsv41_verify_rows.ARMED and dsv41_verify_rows.exchange(runner, fb, key, local):
        return output
    if can_greedy:
        HITS[key.size] = HITS.get(key.size, 0) + 1
        return output
    if MODE == 1:
        return output
    # Same TP gather + vocabulary trim + float conversion as LogitsProcessor.
    # A private wrapper avoids retaining or modifying the captured output.
    import copy

    result = copy.copy(output)
    result.next_token_logits = processor._logits_gatherer(local)[:, :VOCAB].contiguous().float()
    return result


def flush(rank):
    if not HITS and not EVENTS and STATS is None:
        return
    vals = [0, 0, 0] if STATS is None else STATS.cpu().tolist()
    if HITS or EVENTS or any(vals):
        with (ROOT / f"target-{rank}.jsonl").open("a") as f:
            print(json.dumps(dict(at=time.time(), events=EVENTS, counts=vals, hits=HITS)), file=f)
    if STATS is not None:
        STATS.zero_()
    EVENTS.clear()
    HITS.clear()
