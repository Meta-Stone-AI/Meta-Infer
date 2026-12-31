"""Prefill layer 20. All positions still write their normal cache entries.
After the source projections and queries, only the last window per request
has a reader. Keep the primary projection M and physical row numbering.
"""

from pathlib import Path
import torch, json
from sglang.srt import dsv41_schedule
from sglang.srt.runtime_context import get_parallel
from sglang.srt.layers.cp.base import is_interleave
from sglang.srt.dsv41_prefill_segment import agree

ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
READY = set()
VETO = set()
CURRENT = None
COUNTS = {}


def select(model, attn, tail, batch, x, i, p, mode):
    if (
        not mode
        or mode in VETO
        or not is_interleave()
        or i != 20
        or model.late_layer_start != 21
        or model.end_layer != 40
        or p.pp_size != 1
        or p.dp_size != 1
        or p.attn_cp_size != 8
        or p.tp_size != 8
        or p.moe_ep_size != 4
        or p.tp_rank != p.attn_cp_rank
        or batch.encoder_swa_replay
        or not batch.forward_mode.is_extend_without_speculative()
        or not dsv41_schedule.CONFIG["trim"]
        or attn.trtllm_attn
        or not attn.enable_decoder_swa_bounded_replay
        or attn.token_to_kv_pool.request_window is not None
        or not x.is_cuda
        or torch.cuda.is_current_stream_capturing()
        or attn.forward_metadata.late_layer_tail is not None
        or tail.cp_metadata is None
    ):
        return None
    from sglang.kernels.ops.attention.flash_mla_sm120 import _sm120_default_backend, SM120_DECODE_MAX_TOKENS

    if _sm120_default_backend != "flashinfer" or SM120_DECODE_MAX_TOKENS != 64:
        return None
    c = batch.attn_cp_metadata
    if c is None or c.local_index is not None or c.gather_index is not None:
        return None
    # All ranks take the branch together. Unbalanced windows use the original.
    n = int(c.total_seq_lens)
    b = batch.batch_size
    if not 1 <= b <= 32 or n < 2048 or n > 32768 or 128 * b * 2 > n:
        return None
    if mode <= 3 and n % 64:
        return None
    # The indexer receives only logical queries. The output projection
    # receives the complete transport matrix with padding at its end.
    physical = (n + 63) // 64 * 8
    logical = tuple((n + 7 - j) // 8 for j in range(8))
    if tuple(c.per_rank_actual_token) != (physical,) * 8:
        return None
    if tuple(c.per_rank_logical_token or c.per_rank_actual_token) != logical:
        return None
    if any(int(t) < 128 for t in batch.extend_seq_lens_cpu):
        return None
    if tuple(tail.extend_seq_lens_cpu) != (128,) * b:
        return None
    assert tuple(tail.local_lens_cpu) == (16,) * b and not tail.pad_rows
    assert tail.contiguous_start is None and tail.token_indices.numel() == 16 * b
    assert tail.token_indices.dtype == torch.int64 and x.shape[0] == physical
    a = model.layers[i].self_attn
    if (
        a.compress_ratio != 1
        or a.indexer is None
        or not a.indexer.is_candidate_source
        or a.compressor is None
        or a.indexer.uses_candidates
    ):
        return None
    even = n % 64 == 0 and all(int(t) % 8 == 0 for t in batch.extend_seq_lens_cpu)
    if mode in (2, 3) and not even:
        return None
    ctx = Context(physical * 8, b, tail, mode)
    ctx.real = n
    ctx.logical = logical[p.attn_cp_rank]
    ctx.use_moe = mode in (2, 3) or mode == 5 and even
    return ctx


class Context:
    def __init__(self, n, b, tail, mode):
        self.n, self.b, self.mode = n, b, mode
        self.real = n
        self.logical = n // 8
        self.use_moe = False
        self.take = tail.token_indices
        self.used = self.take.numel()
        self.dense = self.attended = False
        self.inspect = False
        self.moe = False
        self.attention = None
        self.tail = tail
        self.padded = self.take
        if self.used <= 64:
            # >64 chooses the same paged prefill implementation on SM120.
            self.padded = torch.cat((self.take, self.take[-1:].expand(80 - self.used)))

    def queries(self, q, sf, w, ks, lens, publish_lens, q_lens_cpu):
        assert not self.dense and tuple(publish_lens) == tuple(self.tail.local_lens_cpu)
        assert sum(q_lens_cpu) == self.logical
        assert all(z.shape[0] == self.logical for z in (q, sf, w, ks, lens))
        if self.inspect:
            expected = []
            start = 0
            for n, t in zip(q_lens_cpu, publish_lens, strict=True):
                start += n
                expected.extend(range(start - t, start))
            assert expected == self.take.tolist()
        self.dense = True
        return tuple(z.index_select(0, self.take) for z in (q, sf, w, ks, lens))

    def attend(self, fn, **kw):
        assert self.dense and not self.attended
        n = kw["q"].shape[0]
        assert n in (self.n // 8, self.logical) and n > 64
        for k in ("q", "indices", "topk_length", "extra_indices_in_kvcache", "extra_topk_length"):
            a = kw[k]
            if a is not None:
                assert a.shape[0] == n
                kw[k] = a.index_select(0, self.padded)
        o = fn(**kw)[0][: self.used]
        self.attended = True
        if self.inspect:
            self.attention = o.clone()
        # Do not expose inactive rows. The original M, positions and strides
        # are retained for the row-independent output projection.
        full = o.new_zeros(n, *o.shape[1:])
        return full.index_copy_(0, self.take, o), None


def snapshot(attn, ctx, result):
    take = ctx.take
    cache = attn.forward_metadata.core_attn_metadata
    ref = attn.candidate_masks
    assert isinstance(ref, list) and len(ref) == ctx.b
    # Snapshots are taken from live buffers before the second call overwrites
    # them. Only rows of these outputs reachable by downstream readers count.
    tensors = {f"return{i}": v.index_select(0, take).clone() for i, v in enumerate(result)}
    for name, fn in [
        ("page", cache.sparse_page_indices),
        ("raw", cache.sparse_raw_indices),
        ("length", cache.sparse_topk_lengths),
    ]:
        v = fn(1)
        if v is not None:
            tensors[name] = v.index_select(0, take).clone()
    for i, v in enumerate(ref):
        assert v.shape[0] >= 16
        tensors[f"mask{i}"] = v[-16:].clone()
    tensors["mla"] = ctx.attention
    kv = attn.token_to_kv_pool
    loc = cache.swa_out_cache_loc
    if loc is not None:
        pages = torch.unique(loc.flatten().long() // kv.swa_page_size)
        tensors["swa"] = kv.get_swa_key_buffer_radix(20).view(torch.uint8).index_select(0, pages)
    return tensors


def record(p, **data):
    with (ROOT / f"terminal-{p.tp_rank}.jsonl").open("a") as h:
        print(json.dumps(data), file=h)


def run(model, attn, tail, batch, x, i, fn):
    global CURRENT
    p = get_parallel()
    cfg = dsv41_schedule.CONFIG
    ctx = select(model, attn, tail, batch, x, i, p, cfg["terminal"])
    if ctx is None:
        return fn()
    key = (ctx.mode, ctx.b, min(4, (ctx.n - 1) // 8192), int(max(batch.seq_lens_cpu) > 131072))
    if ctx.mode > 3:
        key += (int(ctx.real % 8 != 0), int(ctx.real % 64 != 0), int(ctx.use_moe))
    if ctx.use_moe:
        key += (ctx.n,)
    ctx.inspect = key not in READY or dsv41_schedule.diagnostic(ROOT / "prefill-check")
    assert getattr(attn, "_dsv41_terminal", None) is None
    try:
        assert CURRENT is None
        if ctx.use_moe:
            CURRENT = ctx
        attn._dsv41_terminal = ctx
        result = fn()
        assert ctx.dense and ctx.attended
    finally:
        CURRENT = None
        attn._dsv41_terminal = None
    if not ctx.inspect:
        COUNTS[key] = COUNTS.get(key, 0) + 1
        if COUNTS[key] in (1, 32, 512):
            record(p, event="hit", key=key, n=ctx.n, count=COUNTS[key])
        return result
    current = snapshot(attn, ctx, result)
    # Recompute the same source layer unmodified. It overwrites KV at the
    # same positions and restores all original masks and physical indices.
    try:
        attn._dsv41_terminal_ref = ctx
        reference = fn()
    finally:
        attn._dsv41_terminal_ref = None
    expected = snapshot(attn, ctx, reference)
    assert set(current) == set(expected)
    bad = [
        k
        for k, v in current.items()
        if v.shape != expected[k].shape
        or v.dtype != expected[k].dtype
        or not torch.equal(v.contiguous().view(torch.uint8), expected[k].contiguous().view(torch.uint8))
    ]
    ok = agree(not bad)
    record(
        p,
        event="check",
        key=key,
        n=ctx.n,
        used=ctx.used,
        moe=ctx.moe,
        real=ctx.real,
        local=ctx.logical,
        checked={k: v.numel() for k, v in expected.items()},
        bad=bad,
        ok=ok,
    )
    if not ok:
        VETO.add(ctx.mode)
    else:
        READY.add(key)
    return reference
