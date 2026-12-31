"""Reuse complete recipe segments only within the same authenticated session."""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import os
from threading import Lock

MODE = os.getenv("METAINFER_DSV41_TOKEN_CACHE", "off")
SESSION = ContextVar("dsv41_token_session", default=None)
_CACHE = OrderedDict()
_LOCK = Lock()


@contextmanager
def session(raw):
    key = None
    if MODE != "off" and raw is not None:
        sid = raw.headers.get("x-session-id")
        if sid and len(sid) <= 512:
            # Scope to the auth header and session. Only the key digest is retained.
            h = hashlib.sha256()
            for name in ("authorization", "x-api-key", "x-session-id"):
                s = (raw.headers.get(name) or "").encode("utf-8")
                h.update(len(s).to_bytes(8, "little"))
                h.update(s)
            key = h.digest()
    token = SESSION.set(key)
    try:
        yield
    finally:
        SESSION.reset(token)


def encode_segments(tokenizer, segments):
    # Fastokens encodes each recipe segment independently. Never split a BPE
    # segment at a text prefix, or treat literal control tokens as special.
    session_id = SESSION.get()
    if session_id is None or MODE != "on":
        return tokenizer.encode_segments(segments).ids
    key = (session_id, id(tokenizer))
    with _LOCK:
        previous, ids = _CACHE.get(key, ((), ()))
    if previous and tuple(segments[: len(previous)]) == previous:
        suffix = segments[len(previous) :]
        return list(ids) + (tokenizer.encode_segments(suffix).ids if suffix else [])
    result = tokenizer.encode_segments(segments).ids
    if len(result) <= 32768 and sum(len(s) for s, _ in segments) <= 131072:
        with _LOCK:
            _CACHE[key] = (tuple(segments), tuple(result))
            _CACHE.move_to_end(key)
            if len(_CACHE) > 64:
                _CACHE.popitem(last=False)
    return result


def flush():
    with _LOCK:
        _CACHE.clear()
