"""Single-node DSpark compact validation. Use native causal layout and sampler.

Select the most cost-effective occupied graph tier given the upstream model's
lagged prefix survival scores. Native DSpark then assigns the budget to requests
using the current scores. Never change proposal or target sampling distributions.
"""

import os, logging
import torch
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json

MODE = int(os.getenv("METAINFER_DSV41_PACK_VERIFY", "0"))
assert MODE in (0, 1, 2)
LOG = logging.getLogger(__name__)
BASE_MENU = (24, 48, 72, 96, 120, 144, 168, 192, 240, 264, 288, 312, 336, 360, 384)


def menu(grid):
    # The full-size tier and the original larger grid must be preserved.
    if not MODE:
        return grid
    assert list(grid) == list(BASE_MENU)
    return sorted(set(grid).union(range(8, 121, 8)))


@lru_cache(12)
def table(slope):
    from sglang.srt.speculative.dspark_components.dspark_sps import SpsCostTable

    assert 0 < slope <= 800
    # Conservative measured total-step anchor 24 rows ~22ms, 96 ~34ms.
    # Use the START of each ceil bucket for the upstream floor-probe lookup.
    tiers = menu(BASE_MENU)
    bounds = [1] + [v + 1 for v in tiers[:-1]]
    rates = [1e6 / (18500 + slope * tier) for tier in tiers]
    return SpsCostTable(sample_batch_tokens=bounds, sample_steps_per_sec=rates, max_batch_tokens=tiers[-1])


HIST = Counter()
COUNT = 0


def account(b, used, full, slope):
    global COUNT
    from sglang.srt.runtime_context import get_parallel

    if get_parallel().tp_rank != 0:
        return
    COUNT += 1
    HIST[f"{b}-{used}-{slope}"] += 1
    if COUNT in (1, 16, 128) or COUNT % 512 == 0:
        with Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics/confidence-rank0.jsonl").open("a") as h:
            print(json.dumps(dict(total=COUNT, hist=HIST)), file=h)


def decision(history, cfg, solve, constructor):
    from sglang.srt import dsv41_schedule

    slope = dsv41_schedule.CONFIG["slope"]
    b, cap = history.shape
    assert cap == 5 and 1 <= b <= 64 and cfg.gamma == 5 and cfg.min_verify_len == 1
    full = b * cap
    if slope == 0 or b == 64:
        result = constructor(budget=full)
    else:
        result = solve(history_survival_probs=history, sps_table=table(slope), cfg=cfg)
        assert 0 <= result.budget <= full
        # Once a graph tier is paid for, use remaining rows up to the full cap.
        tier = next(t for t in menu(BASE_MENU) if t >= b + result.budget)
        result.budget = min(tier - b, full)
    account(b, b + result.budget, full, slope)
    return result
