from __future__ import annotations

from typing import Any

from sglang.srt.utils import request_lifecycle_logger as lifecycle


def newly_admitted_requests(reqs: list[Any]) -> list[Any]:
    """Return requests entering their first forward pass, with a disabled fast path."""
    if not lifecycle.REQUEST_LIFECYCLE_LOG_ENABLED:
        return []
    return [req for req in reqs if req.time_stats.forward_entry_time == 0.0]
