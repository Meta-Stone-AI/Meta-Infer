"""Fixed DeepSeek policy. Admission decisions depend only on replicated scheduler state."""

import os
from pathlib import Path

ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
ROOT.mkdir(parents=True, exist_ok=True)
LAB = False


def diagnostic(marker):
    return False


def init():
    x = dict(
        active=8,
        quantum=4096,
        threshold=8192,
        limit=8,
        chunk=32768,
        min_steps=0,
        coalesce=0,
        burst=0,
        delay_min=0,
        split_after=1,
        slope=150,
        late=0,
        project=0,
        engram=0,
        waves=0,
        radix=0,
        hc_verify=0,
        terminal=0,
        vocab=0,
        mtile=0,
        packed=0,
        live=0,
        target=0,
        rows=0,
    )
    for key in x:
        x[key] = int(os.getenv("METAINFER_DSV41_POLICY_" + key.upper(), x[key]))
    x.update(
        trim=int(os.getenv("METAINFER_DSV41_TRIM_PUBLICATION", "0")),
        read=int(os.getenv("METAINFER_DSV41_PREFILL_READ", "0")),
        query=int(os.getenv("METAINFER_DSV41_PREFILL_QUERY", "0")),
        tails=int(os.getenv("METAINFER_DSV41_TAIL_MAX_BS", "1")),
        cp=int(os.getenv("METAINFER_DSV41_CP_IRREGULAR", "0")),
        pipe=int(os.getenv("METAINFER_DSV41_CP_PIPELINE", "0")),
        token=int(os.getenv("METAINFER_DSV41_TOKEN_CACHE", "off") == "on"),
    )
    x.update(
        span=int(os.getenv("METAINFER_DSV41_SEGMENT_MAX_BS", "0")),
        body=int(os.getenv("METAINFER_DSV41_BODY_ROWS", "0")),
    )
    return x


CONFIG = init()
BASE = CONFIG.copy()


def validate(x):
    assert set(x) == set(BASE)
    assert all(type(v) == int and v >= 0 for v in x.values())
    assert all(x[k] <= 1 for k in ("trim", "query", "pipe", "token"))
    assert x["span"] <= 16 and x["body"] <= 768
    assert x["read"] <= 2 and x["cp"] <= 2 and 1 <= x["tails"] <= 16
    assert 1 <= x["active"] <= 64 and 1 <= x["split_after"] <= 64
    assert 0 <= x["threshold"] <= 32768 and 1 <= x["quantum"] <= 32768
    assert x["chunk"] in (4096, 6144, 8192, 10240, 12288, 16384, 20480, 24576, 28672, 32768)
    assert 0 <= x["min_steps"] <= x["limit"] <= 32
    assert 0 <= x["coalesce"] <= 32 and 0 <= x["burst"] <= 32 and x["delay_min"] <= 32768
    assert 0 <= x["slope"] <= 800 and 0 <= x["late"] <= 2 and 0 <= x["project"] <= 2 and x["engram"] <= 3
    assert x["rows"] in (0, 1)
    assert x["target"] in (0, 1)
    assert x["live"] in (0, 1, 2, 3)
    assert x["packed"] in (0, 1)
    assert x["mtile"] in (0, 1)
    assert x["vocab"] <= 1
    assert x["hc_verify"] in (0, 1) and x["terminal"] in (0, 1, 2, 3, 4, 5)
    assert 0 <= x["waves"] <= 8 and 0 <= x["radix"] <= 3


validate(BASE)


def slots(n, running):
    cfg = CONFIG
    if running < cfg["active"] or n < cfg["threshold"]:
        return 0
    return min(cfg["limit"], max(cfg["min_steps"], n // cfg["quantum"]))


def chunk(budget, running):
    cfg = CONFIG
    if running < cfg["split_after"] or budget is None or budget <= 0:
        return budget
    return min(budget, cfg["chunk"])


def delay(scheduler, running):
    # Optionally coalesce admissions for a bounded number of decode steps.
    # Never wait while idle or defer the continuation of a chunked request.
    cfg = CONFIG
    remaining = getattr(scheduler, "_prefill_wait_steps", 0)
    if (
        not cfg["coalesce"]
        or not cfg["burst"]
        or running < cfg["active"]
        or scheduler.chunked_req is not None
        or not scheduler.waiting_queue
        or len(scheduler.waiting_queue) >= cfg["burst"]
        or (
            cfg["delay_min"]
            and any(len(req.origin_input_ids) < cfg["delay_min"] for req in scheduler.waiting_queue)
        )
    ):
        scheduler._prefill_wait_steps = 0
        return False
    if remaining >= cfg["coalesce"]:
        scheduler._prefill_wait_steps = 0
        return False
    scheduler._prefill_wait_steps = remaining + 1
    return True
