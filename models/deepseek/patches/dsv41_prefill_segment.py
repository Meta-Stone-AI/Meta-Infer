"""Fixed, index-free CP8 spans of the SWA tail, with the same KV and FP8 wire arithmetic."""

import json, os, threading
from copy import copy
from pathlib import Path
from sglang.srt import dsv41_schedule
import torch
import msgspec
from sglang.srt import dsv41_tail_mlp as mlp

ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
TLS = threading.local()
MAX = int(os.environ.get("METAINFER_DSV41_SEGMENT_MAX_BS", "0"))
assert 0 <= MAX <= 16
STARTS = (21, 25, 29, 33, 37)


def capturing():
    return bool(getattr(TLS, "inside", False))


def event(**fields):
    with (ROOT / f"segment-{TLS.rank}.jsonl").open("a") as f:
        print(json.dumps(fields), file=f)


def begin(model, batch, attn, cp, parallel, aux):
    if (
        not MAX
        or not cp
        or not getattr(mlp.state, "active", False)
        or mlp.state.mode != "on"
        or not 1 <= batch.batch_size <= MAX
        or model.late_layer_start != 21
        or model.end_layer != 40
        or attn.token_to_kv_pool.request_window is not None
        or torch.cuda.is_current_stream_capturing()
        or getattr(TLS, "disabled", False)
    ):
        return None
    f = attn.forward_metadata
    tail = f.late_layer_tail
    b = batch.batch_size
    if (
        tail is None
        or tail.pos_global is None
        or tail.pos_global.numel() != b * 128
        or tail.swa_out_cache_loc.numel() != b * 128
        or f.core_attn_metadata.c1_sparse_page_indices.shape[-1] != 512
        or not batch.forward_mode.is_extend_without_speculative()
        or tuple(tail.cp_metadata.per_rank_actual_token) != (16 * b,) * 8
        or tuple(tail.cp_metadata.per_rank_logical_token or tail.cp_metadata.per_rank_actual_token)
        != (16 * b,) * 8
        or tail.cp_metadata.gather_index is None
        or tail.cp_metadata.gather_index.numel() != 128 * b
        or parallel.pp_size != 1
        or parallel.dp_size != 1
    ):
        return None
    # Eligibility is uniform across ranks. The cache keys never involve data,
    # cache addresses, per-rank row values, or per-stream timing.
    if not hasattr(TLS, "cache"):
        TLS.rank = parallel.attn_cp_rank
        TLS.cache = {}
        TLS.stream = torch.cuda.current_stream().cuda_stream
        TLS.pool = torch.cuda.graph_pool_handle()
        for i in STARTS:
            for j in range(i, i + 3):
                layer = model.layers[j]
                assert (
                    layer.engram is None
                    and layer.self_attn.compressor is None
                    and layer.self_attn.indexer is None
                    and layer.self_attn.compress_ratio == 1
                )
        event(action="init", aux=list(model.dspark_layers_to_capture or []), rank=TLS.rank)
    if torch.cuda.current_stream().cuda_stream != TLS.stream:
        return None
    return run


def run_layer(layer, positions, residual, ids, batch, global_ids, pre):
    """Execute on a private residual stream, leaving the caller's stream intact."""
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
    from sglang.srt.models import deepseek_v4_boundary as hc_boundary
    from sglang.srt.models.deepseek_v4_mhc import HcState

    local = copy(batch)
    hidden = residual_batch.set_written(HcState(residual, pre), local)
    try:
        output = layer(
            positions=positions,
            hidden_states=hidden,
            input_ids=ids,
            forward_batch=local,
            input_ids_global=global_ids,
            allow_cross_layer_fusion=False,
        )
        state = hc_boundary.materialize(output, local)
        return state.residual, state.pre
    finally:
        residual_batch.clear(local)


def inputs(pos, x, ids, global_ids, pre, batch, backend):
    f = backend.forward_metadata
    t = f.late_layer_tail
    u = f.core_attn_metadata
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.shape[0] == 16 * batch.batch_size
    return (
        pos,
        x,
        ids,
        global_ids,
        pre,
        t.swa_out_cache_loc,
        t.pos_global,
        u.swa_page_indices,
        u.swa_topk_lengths,
        u.c1_sparse_page_indices,
        u.c1_sparse_topk_lengths,
        batch.attn_cp_metadata.gather_index,
        batch.num_token_non_padded,
    )


def compute(model, i, batch, backend, aux, values):
    pos, x, ids, gids, pre, loc, pos_g, swa_idx, swa_len, c1_idx, c1_len, gidx, n = values[:13]
    whole = len(values) > 13
    end = 40 if whole else i + 3
    original = backend.forward_metadata
    state = copy(original)
    u = state.core_attn_metadata = copy(original.core_attn_metadata)
    u.swa_page_indices = swa_idx
    u.swa_topk_lengths = swa_len
    u.c1_sparse_page_indices = c1_idx.clone() if whole else c1_idx
    if whole and u.c1_sparse_raw_indices is not None:
        u.c1_sparse_raw_indices = torch.empty_like(u.c1_sparse_raw_indices)
    u.c1_sparse_topk_lengths = c1_len
    u.swa_out_cache_loc = loc
    state.low_ratio_pos_i64 = pos_g
    state.q_pad_buffer = None
    fb = copy(batch)
    fb.num_token_non_padded = n
    cp = fb.attn_cp_metadata = copy(batch.attn_cp_metadata)
    cp.gather_index = gidx
    state.late_layer_tail = msgspec.structs.replace(
        original.late_layer_tail, positions=pos, cp_metadata=cp, swa_out_cache_loc=loc, pos_global=pos_g
    )
    carry = []
    pages = []
    ctx = backend._dsv41_late
    if whole:
        from sglang.srt import dsv41_late_prefill

        assert i == 21 and ctx is not None
        # During capture, replace every request-dependent pointer by static
        # buffers. Warmup and numerical rechecks deliberately use dense eager.
        if capturing():
            backend._dsv41_late = dsv41_late_prefill.Case(values[13], values[14], 2)
        else:
            backend._dsv41_late = None
    previous = mlp.state.active
    try:
        # No nested CUDA graph sites; exactly the same local projections and
        # MoE used by the fallback. Reuse the native CP collectives in order.
        mlp.state.active = False
        backend.forward_metadata = state
        for j in range(i, end):
            if aux and j in model.dspark_layers_to_capture:
                carry.append(x.mean(dim=1))
            x, pre = run_layer(model.layers[j], pos, x, ids, fb, gids, pre)
            if whole and j in (24, 28, 32, 36):
                pages.append(u.c1_sparse_page_indices.clone())
        return (x, pre, *carry, *pages)
    finally:
        backend._dsv41_late = ctx
        backend.forward_metadata = original
        mlp.state.active = previous


def copy_kv(backend, i, loc, whole=False):
    # Copy every touched *physical page* including scales and RoPE. Comparing
    # whole pages also detects wrong writes to neighbouring tokens.
    kv = backend.token_to_kv_pool
    pages = torch.unique((loc.flatten().long() // kv.swa_page_size))
    return tuple(
        kv.get_swa_key_buffer_radix(j).view(torch.uint8).index_select(0, pages)
        for j in range(i, 40 if whole else i + 3)
    )


def agree(ok):
    import torch.distributed as dist
    from sglang.srt.distributed import get_tp_group

    x = torch.tensor(int(ok), device="cuda", dtype=torch.int32)
    dist.all_reduce(x, op=dist.ReduceOp.MIN, group=get_tp_group().device_group)
    return bool(x.item())


class Slot:
    def __init__(self, args):
        self.signature = mlp.signature(args)
        self.args = tuple(mlp.duplicate(x) for x in args)
        self.warm = self.checked = self.replayed = 0
        self.graph = None

    def replay(self, fn, inputs, pool=None):
        for x, y in zip(self.args, inputs, strict=True):
            if x is not None:
                x.copy_(y)
        if self.graph is None:
            g = torch.cuda.CUDAGraph()
            TLS.inside = True
            try:
                g.capture_begin(pool=TLS.pool if pool is None else pool, capture_error_mode="thread_local")
                try:
                    self.out = fn(self.args)
                finally:
                    g.capture_end()
            finally:
                TLS.inside = False
            self.graph = g
        self.graph.replay()
        self.replayed += 1
        # A later span may reuse the capture pool in this forward. Never
        # let any captured output escape without making an independent copy.
        return tuple(x.clone() for x in self.out)


def run(model, i, pos, x, ids, batch, global_ids, pre, backend, aux):
    if getattr(TLS, "disabled", False):
        return None
    b = batch.batch_size
    data = inputs(pos, x, ids, global_ids, pre, batch, backend)
    ctx = backend._dsv41_late
    whole = bool(ctx is not None and ctx.level >= 2)
    if whole:
        assert i == 21
        data = (*data, ctx.req, ctx.blocks)
    key = (b, i, bool(aux), whole)
    if key not in TLS.cache:
        TLS.cache[key] = Slot(data)
    item = TLS.cache[key]
    assert item.signature == mlp.signature(data), "unexpected tensor metadata in CP tail"

    def fn(args):
        return compute(model, i, batch, backend, aux, args)

    if item.warm < 2:
        item.warm += 1
        eager = fn(data)
        return eager[:-4] if whole else eager
    check = item.checked < 3 or dsv41_schedule.diagnostic(ROOT / "segment-check")
    got = item.replay(fn, data)
    if check:
        # Replay first. A missing write must not be masked by eager
        # execution prepopulating these same cache locations.
        actual = copy_kv(backend, i, data[5], whole)
        expected = fn(data)
        reference = copy_kv(backend, i, data[5], whole)
        same = [torch.equal(a, b) for a, b in zip(got, expected, strict=True)]
        kv = [torch.equal(a, b) for a, b in zip(actual, reference, strict=True)]
        ok = agree(all(same) and all(kv))
        item.checked += 1
        event(action="compare", bs=b, start=i, whole=whole, outputs=same, kv=kv, n=item.checked, all_equal=ok)
        if not ok:
            TLS.disabled = True
            raise RuntimeError(
                "Segment graph qualification failed; stop serving until KV cache has been cleared"
            )
    if item.replayed in (1, 4, 32, 256, 1024) or item.replayed % 4096 == 0:
        event(action="replay", bs=b, start=i, whole=whole, count=item.replayed)
    return got[:-4] if whole else got
