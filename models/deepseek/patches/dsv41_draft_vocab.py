"""Use the TP candidate reduction for all-greedy DSpark graph replays.

SGLang v1 selects argmax on the logits directly. Its greedy Markov path
reduces (score, global token ID) candidates per vocabulary shard, including
ties and padded columns. Sampling replays keep their original logits buffer.
"""

import logging
import os
from dataclasses import replace

import torch

logger = logging.getLogger(__name__)
RUNNER = None


def attach(runner, sampler):
    global RUNNER
    from sglang.srt.speculative.dspark_components.dspark_block_accept_estimator import (
        block_accept_estimate_enabled,
    )

    mode = int(os.environ.get("METAINFER_DSV41_VOCAB", "0"))
    if mode not in (0, 1, 2):
        raise ValueError("METAINFER_DSV41_VOCAB must be 0, 1 or 2")
    if not mode or sampler is None:
        return
    head = sampler.markov_head
    shard = getattr(head, "_tp_shard", None)
    if (
        type(head).__name__ != "DSparkV4MarkovHead"
        or shard is None
        or shard.tp_size != 8
        or head.vocab_shard is None
        or head.vocab_size != 129280
        or sampler.gamma != 5
        or sampler.greedy_draft
        or sampler.sharded_accept
        or sampler._markov_walker is not None
        or sampler.acceptance_estimator is not None
        or block_accept_estimate_enabled()
    ):
        return
    sampler.dsv41_capture = False
    sampler.dsv41_greedy = False
    sampler.dsv41_mode = mode
    if mode == 1:
        sampler.dsv41_stats = torch.zeros(2, dtype=torch.int64, device=sampler.out.device)
    runner.dsv41_sampler = sampler
    RUNNER = runner


def label(key):
    if key.variant_label is not None:
        raise ValueError("Greedy capture requires an unlabelled graph")
    return replace(key, variant_label="dsv41_tp_greedy")


def key_for(runner, key, batch):
    from sglang.srt import dsv41_schedule

    sampler = runner.model_runner.dsv41_sampler
    if not sampler.dsv41_greedy or not dsv41_schedule.CONFIG["vocab"] or key.variant_label is not None:
        return key
    fast = label(key)
    return fast if runner.backend.can_run(batch, fast) else key


def report(sampler, event, **values):
    logger.debug("DSpark vocabulary mode %d %s %s", sampler.dsv41_mode, event, values)


def drain(runner):
    sampler = getattr(runner, "dsv41_sampler", None)
    if sampler is not None and sampler.dsv41_mode == 1:
        checked, mismatch = sampler.dsv41_stats.tolist()
        report(sampler, "compare", checked=checked, mismatch=mismatch)
        if mismatch:
            raise RuntimeError(f"DSpark greedy proposal mismatches: {mismatch}/{checked}")
        sampler.dsv41_stats.zero_()


def greedy(sampler, base, hidden, anchor):
    from sglang.srt.speculative.dspark_components.dspark_draft import draft_markov_block

    bs = base.shape[0]
    common = dict(
        markov_head=sampler.markov_head,
        base_logits=base,
        anchor_tokens=anchor,
        draft_hidden=hidden,
        step_temperatures=sampler.params.step_temperatures[:bs],
        noise=sampler._noise,
        tp_sync=sampler._tp_sync,
    )
    fast, _ = draft_markov_block(**common, greedy_draft=True)
    if sampler.dsv41_mode == 1:
        # The ordinary proposal advances the noise counter exactly once.
        ref, _ = draft_markov_block(**common, logits_out=sampler._step_logits(base)[:bs])
        sampler.dsv41_stats[0].add_(ref.numel())
        sampler.dsv41_stats[1].add_((ref != fast).sum())
        return ref
    # All-greedy requests in a sampling-enabled graph still consume one block
    # offset. Subsequent mixed rows must see the same Philox stream as v1.
    sampler._noise.offset.add_(1)
    return fast
