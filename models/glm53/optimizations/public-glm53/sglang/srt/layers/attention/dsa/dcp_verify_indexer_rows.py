"""Opt-in DCP4 split of target-verify indexer query batches."""

from __future__ import annotations

import logging
import math
import os

import torch

from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2, topk_transform_paged_v2
from sglang.srt.distributed.parallel_state import get_dcp_group
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa.utils import (
    resolve_paged_mqa_logits_metadata_fn,
)
from sglang.srt.runtime_context import get_parallel


logger = logging.getLogger(__name__)
MODE = os.environ.get("METAINFER_GLM53_DCP_VERIFY_INDEXER_ROWS_MODE", "off")
if MODE not in {"off", "check", "on", "audit", "grouped"}:
    raise ValueError(f"Invalid DCP Verify indexer rows mode: {MODE!r}")

_LOGGED_BUCKETS: set[int] = set()


def try_sharded_verify_topk(
    metadata,
    scorer,
    query: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    topk_lens: torch.Tensor,
    table: torch.Tensor,
    batch: int,
    width: int,
    page_size: int,
    max_len: int,
    num_sms: int,
) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
    """Gather logical positions, then resolve their physical slots on each rank.

    All ranks in the DCP group have the same Verify rows and the full index K.
    The MLA cache may have different physical ownership by rank.
    """
    if (
        get_parallel().attn_dcp_size != 4
        or not 8 <= batch <= 12
        or width != 4
        or page_size != 64
        or query.shape != (batch * width, 32, 128)
        or context_lens.shape != (batch * width, 1)
        or table.shape[0] != batch * width
        or topk_lens.numel() != batch * width
        or metadata.force_unfused_topk
        or not metadata.topk_backend.should_use_topk_v2()
        or metadata.topk_transform_method != TopkTransformMethod.PAGED
        or metadata.attn_metadata.indexer_logical_page_table is not None
    ):
        return None

    group = get_dcp_group()
    assert group.world_size == 4
    slots_per_rank = math.ceil(batch / group.world_size)
    start = min(batch, group.rank_in_group * slots_per_rank)
    stop = min(batch, start + slots_per_rank)
    rows = slice(start * width, stop * width)
    local_output = torch.full(
        (slots_per_rank * width, 2048), -1, dtype=torch.int32, device=query.device
    )
    if stop > start:
        local_context = context_lens[rows].contiguous()
        local_topk_lens = topk_lens.reshape(-1)[rows]
        schedule = resolve_paged_mqa_logits_metadata_fn()(
            local_context, page_size, num_sms
        )
        logits = scorer(
            query[rows].unsqueeze(1),
            cache,
            weights[rows],
            local_context,
            table[rows],
            schedule,
            max_len,
            clean_logits=False,
        )
        topk_transform_paged_v2(
            logits,
            local_topk_lens,
            None,
            local_output[: (stop - start) * width],
            page_size,
            plan_topk_v2(local_topk_lens),
        )

    gathered = local_output.new_empty((group.world_size * local_output.shape[0], 2048))
    group.all_gather_into_tensor(gathered, local_output)
    raw_ids = gathered[: batch * width]
    page_ids = table.gather(1, raw_ids.clamp_min(0).to(torch.int64) // page_size)
    output = torch.where(raw_ids >= 0, page_ids * page_size + raw_ids % page_size, -1)
    if batch not in _LOGGED_BUCKETS:
        _LOGGED_BUCKETS.add(batch)
        logger.info(
            "DCP Verify indexer query rows active: mode=%s batch=%d next_n=%d local_rank=%d local_items=%d",
            MODE, batch, width, group.rank_in_group, stop - start,
        )
    return output, raw_ids, rows.start, rows.stop


def check_result(reference: torch.Tensor, candidate: torch.Tensor) -> None:
    """Record differences through the CUDA Graph without host synchronization."""
    same_ids = reference.sort(dim=1).values.eq(candidate.sort(dim=1).values).all()
    torch._assert_async(same_ids, "DCP Verify sharded indexer physical top-k mismatch")


# Debug-only CUDA Graph snapshots. Pinned buffers are allocated during warmup.
# Captured work updates the host buffers without touching the serving stream
# from the logger's background thread.
_SNAPSHOTS: dict[tuple[int, int], torch.Tensor] = {}
_DIAG_THREAD_STARTED = False


def _log_snapshots():
    import time

    previous = {}
    while True:
        time.sleep(0.6)
        for key, slot in list(_SNAPSHOTS.items()):
            row = slot.tolist()
            if row != slot.tolist() or row[0] < 16384:
                continue
            signature = tuple(int(value > 0) for value in row[1:])
            if previous.get(key) == signature:
                continue
            previous[key] = signature
            logger.info(
                "DCP Indexer audit layer=%d batch=%d max_ctx=%d wrong_slots=%d "
                "wrong_owned_slots=%d score_violations=%d invalid_slots=%d "
                "mapping_errors=%d grouped_wrong_slots=%d",
                *key,
                *row,
            )


def grouped_scores(
    scorer, query, cache, weights, row_context, table, batch, width, page_size,
    max_len, num_sms,
):
    context = row_context.view(batch, width)
    schedule = resolve_paged_mqa_logits_metadata_fn()(context, page_size, num_sms)
    return scorer(
        query.reshape(batch, width, 32, 128), cache, weights, context, table[::width],
        schedule, max_len, clean_logits=False,
    )


def audit_indexer_result(
    layer_id, batch, reference, candidate, logits, grouped, lengths, metadata,
    table, page_size,
):
    global _DIAG_THREAD_STARTED
    key = (layer_id, batch)
    slot = _SNAPSHOTS.get(key)
    if slot is None:
        if torch.cuda.is_current_stream_capturing():
            return
        slot = torch.zeros(7, dtype=torch.int32, device="cpu", pin_memory=True)
        _SNAPSHOTS[key] = slot
    if not _DIAG_THREAD_STARTED:
        import threading

        threading.Thread(target=_log_snapshots, daemon=True).start()
        _DIAG_THREAD_STARTED = True

    physical, raw, start, stop = candidate
    lengths = lengths.reshape(-1)
    plan = metadata.attn_metadata.topk_v2_plan
    expected_raw = torch.empty_like(raw)
    topk_transform_paged_v2(logits, lengths, None, expected_raw, page_size, plan)
    grouped_raw = torch.empty_like(raw)
    topk_transform_paged_v2(grouped, lengths, None, grouped_raw, page_size, plan)
    reference_raw_set = expected_raw.sort(dim=1).values
    candidate_raw_set = raw.sort(dim=1).values
    reference_set = reference.sort(dim=1).values
    discord = reference_set.ne(physical.sort(dim=1).values)
    ref_page = table.gather(1, expected_raw.clamp_min(0).to(torch.int64) // page_size)
    ref_physical = torch.where(expected_raw >= 0, ref_page * page_size + expected_raw % page_size, -1)
    selected = logits.gather(1, raw.clamp(0, logits.shape[1] - 1).to(torch.int64))
    expected = logits.gather(1, expected_raw.clamp_min(0).to(torch.int64))
    selected = torch.where(raw >= 0, selected, -torch.inf)
    expected = torch.where(expected_raw >= 0, expected, -torch.inf)
    invalid = ((raw != -1) & ((raw < 0) | (raw >= lengths[:, None]))).sum()
    evidence = (
        lengths.max(),
        discord.sum(),
        candidate_raw_set[start:stop].ne(reference_raw_set[start:stop]).sum(),
        selected.sort(dim=1).values.ne(expected.sort(dim=1).values).sum(),
        invalid,
        ref_physical.sort(dim=1).values.ne(reference_set).sum(),
        grouped_raw.sort(dim=1).values.ne(reference_raw_set).sum(),
    )
    values = torch.stack([value.to(torch.int32) for value in evidence])
    slot.copy_(values, non_blocking=True)

