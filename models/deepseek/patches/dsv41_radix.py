"""No-copy matching for the Python UnifiedRadixCache on int64 token arrays.

This leaves sharding, page boundaries, eviction, and KV ownership unchanged.
Offsets count logical tokens. A bigram span of n consumes n+1 raw IDs. Only
read-only lookups borrow a reference to a request's uncapped token buffer.
"""

from array import array
import json
from pathlib import Path
import numpy as np
from sglang.srt import dsv41_schedule

ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
COUNTS = [0, 0, 0, 0, 0, 0]


def mode():
    return dsv41_schedule.CONFIG["radix"]


def flush(rank):
    if mode() == 3 and any(COUNTS):
        with (ROOT / f"radix-{rank}.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        zip(("comparisons", "tested", "capped", "walk_steps", "saved_ids", "commits"), COUNTS)
                    )
                ),
                file=f,
            )
        COUNTS[:] = [0] * len(COUNTS)


def common(a, b, offset, n):
    if (
        not mode()
        or n < 1024
        or type(a) is not array
        or type(b) is not array
        or a.typecode != "q"
        or b.typecode != "q"
        or a.itemsize != 8
        or b.itemsize != 8
    ):
        return None
    # No raw addresses escape. Both views keep the exporting buffers alive.
    x = np.frombuffer(a, dtype=np.int64, count=n)
    y = np.frombuffer(b, dtype=np.int64, count=n, offset=offset * 8)
    # Avoid scanning the rest of a long unrelated branch on an early miss.
    # Probe geometrically, with vectorized equality in each disjoint slice.
    if mode() == 3:
        COUNTS[0] += 1
    lo = 0
    while lo < n:
        hi = min(n, 4096 if not lo else lo * 8)
        if n <= 2 * hi:
            hi = n
        diff = np.not_equal(x[lo:hi], y[lo:hi])
        i = int(diff.argmax())
        if mode() == 3:
            COUNTS[1] += hi - lo
        if diff[i]:
            return lo + i
        lo = hi
    return n


def align_read(key, page):
    if mode() < 2 or page <= 1 or type(key.token_ids) is not array:
        return key.page_aligned(page)
    logical = len(key) // page * page
    raw = logical + int(bool(key.is_bigram and logical))
    view = type(key)(
        key.token_ids, key.extra_key, is_bigram=key.is_bigram, limit=raw, cache_salt=key.cache_salt
    )
    if mode() == 3:
        old = key.page_aligned(page)
        assert (len(view), view.raw_token_ids(), view.extra_key, view.cache_salt, view.is_bigram) == (
            len(old),
            old.raw_token_ids(),
            old.extra_key,
            old.cache_salt,
            old.is_bigram,
        )
        COUNTS[2] += 1
    return view


def check_child(key, offset, page, child):
    tail = key[offset:] if offset else key
    assert child == (tail.child_key(page) if len(tail) else None)
    assert len(tail) == len(key) - offset
    COUNTS[3] += 1
    if offset:
        COUNTS[4] += len(tail)
