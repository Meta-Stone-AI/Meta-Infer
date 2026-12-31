"""Gather all five TP8 draft projections once, then sample with v1 Philox.

The original W2 weights are replicated. Reconstructing the ordered base
projection before walking the Markov chain avoids a collective per step.
"""

import logging
import os

import torch
import torch.nn.functional as F

from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

logger = logging.getLogger(__name__)
MODE = int(os.environ.get("METAINFER_DSV41_MARKOV", "0"))
if MODE not in (0, 1, 2):
    raise ValueError("METAINFER_DSV41_MARKOV must be 0, 1 or 2")
VOCAB = 129280
# Measured W2 projection layout by graph bucket and padded rank width.
TABLE = {
    (8, 16160): 1,
    (8, 16384): 1,
    (16, 16160): 1,
    (16, 16384): 1,
    (24, 16160): 3,
    (24, 16384): 1,
    (32, 16160): 3,
    (40, 16160): 1,
    (48, 16160): 1,
    (56, 16160): 1,
    (64, 16160): 1,
}
STATS = {}


def flush(rank):
    for key, values in STATS.items():
        checked, logits, tokens = values.tolist()
        if checked:
            logger.info(
                "DSpark Markov comparison rank=%d shape=%s rows=%d logits=%d tokens=%d",
                rank,
                key,
                checked,
                logits,
                tokens,
            )
        values.zero_()


def _gather(base, group):
    bs, steps, part = base.shape
    gathered = base.new_empty((8 * bs * steps, part))
    group.all_gather_into_tensor(gathered, base.view(bs * steps, part))
    ordered = gathered.view(8, bs, steps, part).permute(1, 2, 0, 3)
    return ordered.reshape(bs, steps, 8 * part)[..., :VOCAB]


def _project(latent, weight, variant):
    if variant == 1:
        return F.linear(latent, weight)
    # The 24/32-row unpadded buckets use the rank-local GEMM dimensions.
    stacked = torch.bmm(
        latent.unsqueeze(0).expand(8, -1, -1),
        weight.view(8, VOCAB // 8, 256).transpose(1, 2),
    )
    return stacked.transpose(0, 1).reshape(latent.shape[0], VOCAB)


def run(sampler, base, hidden, anchor):
    bs, steps, part = base.shape
    variant = TABLE.get((bs, part))
    head = sampler.markov_head
    if (
        not MODE
        or not variant
        or steps != 5
        or sampler.greedy_draft
        or sampler.sharded_accept
        or type(head).__name__ != "DSparkV4MarkovHead"
        or head._tp_shard is None
        or head._tp_shard.tp_size != 8
        or head.vocab_shard is None
        or head.vocab_size != VOCAB
        or head.markov_rank != 256
        or not head._opt_markov_w2_bf16
        or base.dtype != torch.bfloat16
        or not base.is_contiguous()
        or head.markov_w2.weight.dtype != torch.bfloat16
        or head.markov_w2.weight.shape != (VOCAB, 256)
    ):
        return None
    shard = head._tp_shard
    group = head._shard_group
    rank = group.rank_in_group
    if (shard.org_vocab_start, shard.org_vocab_end) != (part * rank, min(VOCAB, part * (rank + 1))):
        return None
    full = _gather(base, group)
    dest = sampler._step_logits(base)[:bs]
    tokens = []
    prev = anchor.long()
    noise = sampler._noise
    for j in range(steps):
        latent = head.get_prev_embeddings(prev).to(head.markov_w2.weight.dtype)
        bias = _project(latent, head.markov_w2.weight, variant)
        # The v1 kernel adds the BF16 operands in FP32, stores the logits for
        # verification, and selects using each row's staged temperature.
        candidate = MarkovSampleStep.execute(
            base_logits=full[:, j],
            bias=bias,
            temperatures=sampler.params.step_temperatures[:bs],
            key=noise.key,
            offset=noise.offset,
            step=j,
            step_dtype=head.step_logits_dtype(base.dtype),
            logits_out=dest[:, j],
        )
        prev = sampler._tp_sync.sync(SpecTpSyncSite.DSPARK_DRAFT, candidate)
        tokens.append(prev)
    fast = torch.stack(tokens, dim=1)
    if MODE == 1:
        from sglang.srt.speculative.dspark_components.dspark_draft import draft_markov_block

        # Keep the same offset for the reference and publish its outputs.
        ref, logits = draft_markov_block(
            markov_head=head,
            base_logits=base,
            anchor_tokens=anchor,
            draft_hidden=hidden,
            step_temperatures=sampler.params.step_temperatures[:bs],
            noise=noise,
            tp_sync=sampler._tp_sync,
        )
        key = (bs, part, variant)
        if key not in STATS:
            STATS[key] = torch.zeros(3, device=base.device, dtype=torch.int64)
        counts = STATS[key]
        counts[0].add_(fast.numel())
        counts[1].add_((dest.view(torch.int32) != logits.view(torch.int32)).sum())
        counts[2].add_((fast != ref).sum())
        dest.copy_(logits)
        return ref
    noise.offset.add_(1)
    return fast
