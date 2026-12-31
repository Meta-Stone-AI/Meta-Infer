from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX


logger = logging.getLogger(__name__)

REQUEST_LIFECYCLE_LOG_ENABLED = os.getenv(
    "METAINFER_ENABLE_REQUEST_LIFECYCLE_LOG", "0"
).lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def _is_representative_rank() -> bool:
    """Keep one logger on PP0 per prefill request or per decode DP group."""
    try:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        return (
            parallel.pp_rank == 0
            and parallel.attn_tp_rank == 0
            and parallel.attn_cp_rank == 0
        )
    except (AttributeError, KeyError, RuntimeError, ValueError):
        # A worker can emit once its rank is known. API events bypass this check.
        return False


def log_request_lifecycle(event: str, req: Any, **fields: Any) -> None:
    """Emit one correlation-safe JSON event for a request state transition."""
    if (
        not REQUEST_LIFECYCLE_LOG_ENABLED
        or getattr(req, "no_logs", False)
        or (not event.startswith("request.") and not _is_representative_rank())
    ):
        return

    rid = getattr(req, "rid", None)
    if isinstance(rid, str) and rid.startswith(HEALTH_CHECK_RID_PREFIX):
        return
    payload = {
        "timestamp": time.time(),
        "event": event,
        "rid": rid,
        "bootstrap_room": getattr(req, "bootstrap_room", None),
        "bootstrap_host": getattr(req, "bootstrap_host", None),
    }
    payload.update({key: value for key, value in fields.items() if value is not None})
    logger.info(
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
    )
