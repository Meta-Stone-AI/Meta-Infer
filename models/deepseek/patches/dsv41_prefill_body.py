"""Graph ordinary CP8 blocks between dynamic compressed-KV source layers.

Capture only full, evenly split groups. Admission counts repeated tensor shapes,
not use cases. No padding or changes to the sparse indexer. Keep all aux tensors
live independently of the graph pool for DSpark's current tail selection.
"""

import os, threading, collections, json
from copy import copy
from pathlib import Path
from sglang.srt import dsv41_schedule
import torch
from sglang.srt import dsv41_prefill_segment as block, dsv41_context_parallel

ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
STATE = threading.local()
MAX_ROWS = int(os.environ.get("METAINFER_DSV41_BODY_ROWS", "0"))
assert 0 <= MAX_ROWS <= 768
SIZES = int(os.environ.get("METAINFER_DSV41_BODY_SIZES", "4"))
assert 0 <= SIZES <= 8


def event(**kw):
    with (ROOT / f"body-{STATE.rank}.jsonl").open("a") as f:
        print(json.dumps(kw), file=f)


def begin(model, fb, backend, cp, parallel, aux, x):
    if not MAX_ROWS or not SIZES or not cp or not fb.forward_mode.is_extend_without_speculative():
        return None
    if (
        parallel.pp_size != 1
        or parallel.dp_size != 1
        or parallel.tp_size != 8
        or parallel.attn_cp_size != 8
        or parallel.moe_ep_size != 4
        or model.late_layer_start != 21
        or model.end_layer != 40
        or fb.encoder_swa_replay
        or backend.token_to_kv_pool.request_window is not None
        or torch.cuda.is_current_stream_capturing()
        or backend.trtllm_attn
        or dsv41_context_parallel._EXTEND == 2
    ):
        return None
    c = fb.attn_cp_metadata
    if c is None or c.gather_index is not None or c.local_index is not None:
        return None
    n = int(c.total_seq_lens)
    if n % 64 or not 0 < n <= 8 * MAX_ROWS:
        return None
    rows = n // 8
    if (
        fb.positions.numel() != n
        or fb.out_cache_loc.numel() != n
        or x.shape[0] != rows
        or tuple(c.per_rank_actual_token) != (rows,) * 8
        or tuple(c.per_rank_logical_token or c.per_rank_actual_token) != (rows,) * 8
    ):
        return None
    f = backend.forward_metadata
    if f.late_layer_tail is not None or f.core_attn_metadata.c2_sparse_page_indices.shape[-1] != 512:
        return None
    if not hasattr(STATE, "cache"):
        STATE.cache = {}
        STATE.hits = collections.Counter()
        STATE.keys = set()
        STATE.rank = parallel.attn_cp_rank
        STATE.stream = torch.cuda.current_stream().cuda_stream
        # Independent pool; the window and normal-extend graphs never share
        # any static buffers.
        STATE.pool = torch.cuda.graph_pool_handle()
        for i in (3, 9, 15):
            for j in range(i, i + 5):
                a = model.layers[j]
                assert (
                    a.engram is None
                    and a.self_attn.compressor is None
                    and a.self_attn.indexer is None
                    and a.self_attn.compress_ratio == 2
                )
        event(action="init", rank=STATE.rank, aux=list(model.dspark_layers_to_capture or []))
    if STATE.stream != torch.cuda.current_stream().cuda_stream:
        return None
    # Only cached tensor scalars from the request enter the graph, never
    # request-specific Python conditions. State differences get new slots.
    key = (
        rows,
        bool(aux),
        int(dsv41_context_parallel._DISABLED),
        int(dsv41_context_parallel._EXTEND),
        int(dsv41_context_parallel._PIPE),
    )
    STATE.hits[key] += 1
    if key not in STATE.keys:
        if len(STATE.keys) >= SIZES or STATE.hits[key] < 3:
            return None
        if sum(x[0] for x in STATE.keys) + rows > 2048:
            return None
        STATE.keys.add(key)
    STATE.key = key
    return run


def compute(model, i, fb, backend, aux, values):
    pos, x, ids, gids, pre, loc, pos_g, swa_idx, swa_len, c2_idx, c2_len, cache_loc, n = values
    original = backend.forward_metadata
    f = copy(original)
    u = f.core_attn_metadata = copy(original.core_attn_metadata)
    u.swa_page_indices = swa_idx
    u.swa_topk_lengths = swa_len
    u.c2_sparse_page_indices = c2_idx
    u.c2_sparse_topk_lengths = c2_len
    u.swa_out_cache_loc = loc
    f.low_ratio_pos_i64 = pos_g
    f.q_pad_buffer = None
    batch = copy(fb)
    batch.num_token_non_padded = n
    batch.positions = pos_g
    batch.out_cache_loc = cache_loc
    batch.input_ids_global = gids
    batch.attn_cp_metadata = copy(fb.attn_cp_metadata)
    carry = []
    previous = getattr(block.mlp.state, "active", False)
    try:
        block.mlp.state.active = False
        backend.forward_metadata = f
        for j in range(i, i + 5):
            if aux and j in model.dspark_layers_to_capture:
                carry.append(x.clone())
            x, pre = block.run_layer(model.layers[j], pos, x, ids, batch, gids, pre)
        return (x, pre, *carry)
    finally:
        backend.forward_metadata = original
        block.mlp.state.active = previous


def run(model, i, pos, x, ids, fb, global_ids, pre, backend, aux):
    if STATE.key[2:] != (
        int(dsv41_context_parallel._DISABLED),
        int(dsv41_context_parallel._EXTEND),
        int(dsv41_context_parallel._PIPE),
    ):
        return None
    if global_ids is None or global_ids.numel() != x.shape[0] * 8:
        return None
    u = backend.forward_metadata.core_attn_metadata
    loc = backend.get_swa_out_cache_loc(fb)
    data = (
        pos,
        x,
        ids,
        global_ids,
        pre,
        loc,
        fb.positions,
        u.swa_page_indices,
        u.swa_topk_lengths,
        u.c2_sparse_page_indices,
        u.c2_sparse_topk_lengths,
        fb.out_cache_loc,
        fb.num_token_non_padded,
    )
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.shape[0] == STATE.key[0]
    key = (i, STATE.key)
    if key not in STATE.cache:
        STATE.cache[key] = block.Slot(data)
    item = STATE.cache[key]
    if item.signature != block.mlp.signature(data):
        return None

    def fn(vals):
        return compute(model, i, fb, backend, aux, vals)

    def snapshot():
        kv = backend.token_to_kv_pool
        pages = torch.unique(loc.flatten().long() // kv.swa_page_size)
        return tuple(
            kv.get_swa_key_buffer_radix(j).view(torch.uint8).index_select(0, pages) for j in range(i, i + 5)
        )

    if item.warm < 1:
        item.warm += 1
        return fn(data)
    check = item.checked < 3 or dsv41_schedule.diagnostic(ROOT / "segment-check")
    got = item.replay(fn, data, pool=STATE.pool)
    if check:
        after = snapshot()
        ref = fn(data)
        standard = snapshot()
        same = [torch.equal(a, b) for a, b in zip(got, ref, strict=True)]
        pages = [torch.equal(a, b) for a, b in zip(after, standard, strict=True)]
        ok = block.agree(all(same) and all(pages))
        item.checked += 1
        event(action="compare", start=i, key=STATE.key, n=item.checked, outputs=same, kv=pages, all_equal=ok)
        if not ok:
            raise RuntimeError("Body replay does not match native execution")
    if item.replayed in (1, 4, 32, 256, 1024) or item.replayed % 4096 == 0:
        event(action="replay", start=i, key=STATE.key, count=item.replayed)
    return got
