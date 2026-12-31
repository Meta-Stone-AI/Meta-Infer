"""GLM-5.3 bounded-SPF semantics adapted to the GLM-5.4 scheduler."""

import logging
import os

from sglang.srt.managers.schedule_policies.rankers.base import prefill_work

logger = logging.getLogger(__name__)

NORMAL_BUDGET = 8192
BURST_BUDGET = 16384


def bounded_spf_budget(scheduler, budget):
    """Keep 8K batches except for one otherwise-unserviceable cached head."""
    if (
        os.environ.get("METAINFER_GLM54_ENABLE_BOUNDED_SHORTEST_PREFILL") != "1"
        or getattr(scheduler.disaggregation_mode, "value", scheduler.disaggregation_mode) != "prefill"
        or scheduler.schedule_policy != "shortest-prefill-first"
        or scheduler.chunked_prefill_size != NORMAL_BUDGET
        or budget != NORMAL_BUDGET
        or scheduler.max_prefill_tokens < BURST_BUDGET
        or scheduler.dynamic_chunk_sizer is not None
        or scheduler.is_mixed_chunk
        or scheduler.dllm_config is not None
        or NORMAL_BUDGET % scheduler.page_size
        or NORMAL_BUDGET % (scheduler.truncation_align_size or 1)
    ):
        return budget

    active = scheduler.chunked_req
    if active is None or not scheduler.waiting_queue:
        return NORMAL_BUDGET
    head = scheduler.waiting_queue[0]
    if head.num_matched_prefix_tokens < scheduler.page_size:
        return NORMAL_BUDGET

    work = prefill_work(scheduler.tree_cache, head)
    if not NORMAL_BUDGET - scheduler.page_size < work <= BURST_BUDGET - scheduler.page_size:
        return NORMAL_BUDGET
    active_remaining = len(active.full_untruncated_fill_ids) - active.prefix_len
    # If the active request has no full normal chunk left after this burst, the
    # hot request cannot finish meaningfully earlier: both pay the joint-batch
    # cost and then finish together. Keep the ordinary 8K path in that case.
    if active_remaining <= work + NORMAL_BUDGET:
        return NORMAL_BUDGET

    # A burst is re-armed only after the active request advances one normal
    # budget, preventing repeated 15K arrivals from starving its continuation.
    if active.prefix_len < getattr(active, "_glm54_next_burst", 0):
        return NORMAL_BUDGET
    active._glm54_next_burst = active.prefix_len + NORMAL_BUDGET
    logger.info(
        "GLM54_BOUNDED_SHORTEST_PREFILL_BURST work=%d normal_budget=%d burst_budget=%d "
        "active_prefix=%d active_remaining=%d next_burst=%d",
        work,
        NORMAL_BUDGET,
        BURST_BUDGET,
        active.prefix_len,
        active_remaining,
        active._glm54_next_burst,
    )
    return BURST_BUDGET
