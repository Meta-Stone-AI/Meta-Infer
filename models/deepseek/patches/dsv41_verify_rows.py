"""TP8 request-parallel DSpark target acceptance, no top-p/penalties.

Use an AllToAll transpose so each request is verified once with the complete
vocabulary, in original order. Both random draws are issued at global sizes
on every rank. The draft logits and candidate IDs are already replicated.
"""

import os, json, time, contextlib
from pathlib import Path
import torch
import torch.distributed as dist

V = 129280
# The installed FlashInfer softmax changes reductions at large row counts.
# Keep all sampled requests above the verified graph tier on the full path.
MAX_GRAPH_BS = 16


def receive(x, group):
    m, p = x.shape
    assert p in (16160, 16384) and m % 6 == 0 and m <= 192 and x.is_contiguous()
    assert x.is_cuda and x.dtype in (torch.bfloat16, torch.float32)
    width = ((m // 6 + 7) // 8) * 6
    if m != width * 8:
        send = x.new_zeros((width * 8, p))
        send[:m].copy_(x)
    else:
        send = x
    y = torch.empty_like(send)
    # NCCL communicator created during warm-up. Both endpoints remain alive
    # on the current stream until the exchange and local transpose complete.
    dist.all_to_all_single(y, send, group=group)
    return y.view(8, width, p).transpose(0, 1).reshape(width, 8 * p)[:, :V].contiguous().float()


def uniforms(n, device):
    # Match the two calls and shapes of _accept_sampling_core.
    return (
        torch.rand((n, 5), dtype=torch.float32, device=device),
        torch.rand((n,), dtype=torch.float32, device=device),
    )


def sync_uniforms(t, group):
    # SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE selects TP0 when sync is enabled.
    n = t[0].shape[0]
    g = torch.cat((t[0].reshape(-1), t[1].reshape(-1)))
    dist.broadcast(g, src=0, group=group)
    return g[: 5 * n].view(n, 5), g[5 * n :]


def probabilities(scores, t, k):
    from sglang.kernels.ops.speculative.dspark.dspark_accept import SoftmaxTemp

    n = t.shape[0]
    assert scores.numel() == n * k * V
    return SoftmaxTemp.execute(logits=scores.reshape(n * k, V), temperatures=t, rows_per_request=k).view(
        n, k, V
    )


def accepted(c, prob, dprob, coins):
    from sglang.kernels.ops.speculative.dspark.dspark_accept import (
        chain_speculative_sampling_triton,
        _get_or_create_chain_verify_buffers,
        gather_two_level_bonus_triton,
    )

    b = c.shape[0]
    a, token, sibling, predicts, index, n = _get_or_create_chain_verify_buffers(
        bs=b, draft_token_num=6, device=c.device
    )
    chain_speculative_sampling_triton(
        predicts=predicts,
        accept_index=index,
        accept_token_num=n,
        candidates=c,
        retrive_index=a,
        retrive_next_token=token,
        retrive_next_sibling=sibling,
        uniform_samples=coins[0],
        uniform_samples_for_final_sampling=coins[1],
        target_probs=prob,
        draft_probs=dprob,
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
    )
    bonus = gather_two_level_bonus_triton(accept_index=index, predicts=predicts, correct_len=n)
    return n, bonus


def split(x, c, draft, temps, dtemps, coins, rank, group, inspect=False):
    assert c.ndim == 2 and c.shape[1] == 6 and x.shape[0] % 6 == 0
    b = c.shape[0]
    cap = x.shape[0] // 6
    assert cap * 8 >= b and draft.shape == (b, 5, V)
    lo = cap * rank
    end = min(lo + cap, b)
    n = max(end - lo, 0)
    send = c.new_zeros((cap, 2), dtype=torch.int64)
    prob = dprob = None
    if n > 0:
        dprob = probabilities(draft[lo:end], dtemps[lo:end], 5)
        prob = probabilities(x[: n * 6], temps[lo:end], 6)
        correct, bonus = accepted(c[lo:end], prob, dprob, (coins[0][lo:end], coins[1][lo:end]))
        send[:n, 0].copy_(correct)
        send[:n, 1].copy_(bonus)
    recv = send.new_empty((cap * 8, 2))
    dist.all_gather_into_tensor(recv, send, group=group)
    count = recv[:b, 0].to(torch.int32).contiguous()
    bonus = recv[:b, 1].contiguous()
    out = count, bonus, torch.zeros_like(count)
    return (out, (lo, n, prob, dprob)) if inspect else out


def compare(alt, obs, core, full, c, draft, temps, dtemps, coins):
    # Diagnostic only. Compare every score and both distributions, plus
    # the complete accept result, with exactly the same random draws.
    lo, n, prob, dprob = obs
    b = c.shape[0]
    dp = probabilities(draft, dtemps, 5)
    tp = probabilities(full, temps, 6)
    d = torch.zeros(4, device=c.device, dtype=torch.int64)
    if n > 0:

        def diff(a, b):
            assert a.dtype == b.dtype == torch.float32 and a.shape == b.shape
            return (a.view(torch.int32) != b.view(torch.int32)).sum()

        d[0].copy_(diff(core[: n * 6], full[lo * 6 : (lo + n) * 6]))
        d[1].copy_(diff(prob, tp[lo : lo + n]))
        d[2].copy_(diff(dprob, dp[lo : lo + n]))
    correct, bonus = accepted(c, tp, dp, coins)
    ref = correct, bonus, torch.zeros_like(correct)
    d[3].copy_(sum((a != b).sum() for a, b in zip(alt, ref)))
    return d, ref


MODE = int(os.getenv("METAINFER_DSV41_ROWS", "0"))
assert MODE in (0, 1, 2)
ARMED = False
PENDING = None
COUNTS = {}
NOTES = []


@contextlib.contextmanager
def scope(worker, batch, proposal, s, layout, noop):
    global ARMED, PENDING
    from sglang.srt import dsv41_schedule
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    assert not ARMED and PENDING is None
    yes = (
        MODE
        and dsv41_schedule.CONFIG["rows"]
        and layout is None
        and worker._verify_planner.mode_value == "static"
        and proposal.folded
        and not batch.has_grammar
        and not batch.return_logprob
        and worker._simulate_acc_len <= 0
        and s is not None
        and not s.is_any_greedy
        and not s.is_all_greedy
        and not s.need_top_k_sampling
        and not s.need_top_p_sampling
        and not getattr(s, "need_min_p_sampling", False)
        and noop(s)
        and worker._tp_sync.enabled(SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE)
    )
    try:
        ARMED = bool(yes)
        yield
    except BaseException:
        PENDING = None
        raise
    finally:
        ARMED = False


def exchange(runner, fb, key, local):
    global PENDING
    if (
        not ARMED
        or not fb.forward_mode.is_target_verify()
        or getattr(fb, "return_logprob", False)
        or runner.raw_num_token != runner.raw_bs * 6
        or not 4 <= runner.raw_bs <= key.size <= MAX_GRAPH_BS
        or runner.model_runner.is_draft_worker
    ):
        return False
    from sglang.srt.distributed import get_tp_group
    from sglang.srt import dsv41_target_verify

    assert PENDING is None and MODE == dsv41_target_verify.MODE
    PENDING = (key.size, runner.raw_bs, receive(local, get_tp_group().device_group))
    return True


def consume(c, full, db, s):
    global PENDING
    from sglang.srt.distributed import get_tp_group

    cap, b, x = PENDING
    PENDING = None
    assert c.shape == (b, 6) and db.corrected_logits.shape == (b, 5, V)
    g = get_tp_group()
    rank = g.rank_in_group
    group = g.device_group
    u = sync_uniforms(uniforms(b, c.device), group)
    args = (db.corrected_logits, s.temperatures, db.temperatures, u)
    if MODE == 2:
        assert full is None
        return split(x, c, *args, rank, group)
    assert MODE == 1 and full.shape == (b * 6, V)
    alt, obs = split(x, c, *args, rank, group, inspect=True)
    delta, ref = compare(alt, obs, x, full, c, *args)
    a = COUNTS.get((cap, b))
    if a is None:
        a = COUNTS[(cap, b)] = torch.zeros(6, device=c.device, dtype=torch.int64)
    a[0].add_(1)
    a[1].add_(obs[1])
    a[2:].add_(delta)
    return ref


def flush(rank):
    if not NOTES and not COUNTS:
        return
    data = [[k, b, *v.cpu().tolist()] for (k, b), v in COUNTS.items()]
    with (Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics") / f"verifyrows-{rank}.jsonl").open(
        "a"
    ) as f:
        print(json.dumps(dict(ts=time.time(), events=NOTES, counts=data)), file=f)
    NOTES.clear()
    COUNTS.clear()
