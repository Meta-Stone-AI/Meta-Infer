"""SM120 DSV4.1 target verification. No changes to FP4 quantization or the score function."""

import logging
import os
import torch
import triton
import triton.language as tl

LOG = logging.getLogger(__name__)
MODE = os.environ.get("METAINFER_DSV41_VERIFY_INDEX", "off")
if MODE not in (
    "off",
    "compact",
    "tp8",
    "tp8-compact",
    "ragged",
    "tp8-sparse-ordered",
    "compact-ragged",
    "tp8-compact-ragged",
    "tp8-sparse",
    "tp8-sparse-ragged",
):
    raise ValueError("invalid METAINFER_DSV41_VERIFY_INDEX")
SEEN = set()


@triton.jit
def _amax8(X, LEN, MAXIMA, STRIDE: tl.constexpr, W: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    """Source. One FP32 maximum per 8 columns, original capacity for torch.topk."""
    r = tl.program_id(0)
    begin = tl.program_id(1) * B
    length = tl.load(LEN + r)
    g = begin + tl.arange(0, B)
    if begin * 8 < length:
        columns = begin * 8 + tl.arange(0, B * 8)
        x = tl.load(X + r * STRIDE + columns, mask=(columns < length) & (columns < W), other=-float("inf"))
        values = tl.max(tl.reshape(x, (B, 8)), axis=1)
        nan = tl.max(tl.reshape((x != x).to(tl.int32), (B, 8)), axis=1)
        values = tl.where(nan != 0, float("nan"), values)
        values = tl.where(g == (length - 1) // 8, float("inf"), values)
    else:
        values = tl.full((B,), -float("inf"), tl.float32)
    tl.store(MAXIMA + r * N + g, values, mask=g < N)


@triton.jit
def _pack(X, LEN, BLOCKS, Y, STRIDE: tl.constexpr, W: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    """Read only chosen blocks, in ascending position order, retaining the tail mask."""
    r = tl.program_id(0)
    cols = tl.program_id(1) * B + tl.arange(0, B)
    length = tl.load(LEN + r)
    block = tl.load(BLOCKS + r * N + cols // 8)
    loc = block * 8 + cols % 8
    val = tl.load(X + r * STRIDE + loc, mask=(loc < length) & (loc < W), other=-float("inf"))
    tl.store(Y + r * (N * 8) + cols, val)


@triton.jit
def _remove_invalid(
    X, RAW, BLOCKS, STRIDE: tl.constexpr, W: tl.constexpr, K: tl.constexpr, PACKED: tl.constexpr
):
    r = tl.program_id(0)
    off = r * K + tl.arange(0, K)
    col = tl.load(RAW + off)
    score = tl.load(X + r * STRIDE + col, mask=(col >= 0) & (col < W), other=-float("inf"))
    if PACKED:
        blk = tl.load(BLOCKS + r * (W // 8) + col // 8, mask=(col >= 0) & (col < W), other=0)
        col = blk * 8 + col % 8
    tl.store(RAW + off, tl.where(score > -float("inf"), col, -1))


@triton.jit
def _canonical(RAW):
    # Preserve the low-index tie rule of the underlying radix selector. Make
    # the order of the selected set independent of CTA atomics as well.
    j = tl.program_id(0) * 512 + tl.arange(0, 512)
    x = tl.load(RAW + j)
    y = tl.sort(tl.where(x < 0, 2147483647, x), dim=0)
    tl.store(RAW + j, tl.where(y == 2147483647, -1, y))


@triton.jit
def _restore(
    RAW, TABLE, Y, TS: tl.constexpr, P: tl.constexpr, LOCAL: tl.constexpr, TP: tl.constexpr, K: tl.constexpr
):
    # Input is rank-major, rank i owns i, i+TP, i+2*TP, ...
    r = tl.program_id(0)
    j = tl.arange(0, K)
    col = tl.load(RAW + ((r % TP) * LOCAL + r // TP) * K + j)
    page = tl.load(TABLE + r * TS + col // P, mask=col >= 0, other=0)
    tl.store(Y + r * K + j, tl.where(col < 0, -1, page * P + col % P))


@triton.jit
def _gather_k_pages(SRC, TABLE, LEN, BIDS, DST, D_TABLE, TS: tl.constexpr):
    # One CTA owns eight ordered blocks, i.e. one compact 64-token FP4 page.
    # Original and destination pages each hold 1024 payload words + 64 scale words.
    row = tl.program_id(0)
    page = tl.program_id(1)
    dst_page = row * 256 + page
    offsets = tl.arange(0, 64)
    length = tl.load(LEN + row)
    blocks = tl.load(BIDS + row * 2048 + page * 8 + offsets // 8)
    col = blocks * 8 + offsets % 8
    live = col < length
    owner = tl.load(TABLE + row * TS + col // 64, mask=live, other=0)
    payload = owner * 1088 + col % 64 * 16
    words = tl.arange(0, 16)
    q = tl.load(SRC + payload[:, None] + words[None, :], mask=live[:, None], other=0)
    sf = tl.load(SRC + owner * 1088 + 1024 + col % 64, mask=live, other=0)
    tl.store(DST + dst_page * 1088 + offsets[:, None] * 16 + words[None, :], q)
    tl.store(DST + dst_page * 1088 + 1024 + offsets, sf)
    tl.store(D_TABLE + dst_page, dst_page)


@triton.jit
def _valid_k(LEN, BIDS, NLEN):
    # The most recent block is mandatory and may be partial. Sentinel IDs
    # sort after it. Never include padding in the DeepGEMM or selection range.
    row = tl.program_id(0)
    length = tl.load(LEN + row)
    blocks = tl.load(BIDS + row * 2048 + tl.arange(0, 2048))
    n = tl.sum(tl.maximum(0, tl.minimum(8, length - blocks * 8)), axis=0)
    tl.store(NLEN + row, n)


def sparse_cache(cache, table, lengths, blocks):
    import deep_gemm

    m = table.shape[0]
    assert cache.element_size() == 1 and cache.shape[1:] == (64, 1, 68) and cache.is_contiguous()
    assert blocks.shape == (m, 2048) and blocks.is_contiguous()
    k = cache.new_empty((m * 256, 64, 1, 68))
    t = table.new_empty((m, 256))
    lens = torch.empty_like(lengths)
    _gather_k_pages[(m, 256)](
        cache.view(torch.int32), table, lengths, blocks, k.view(torch.int32), t, table.stride(0), num_warps=4
    )
    _valid_k[(m,)](lengths, blocks, lens, num_warps=4)
    sched = deep_gemm.get_paged_mqa_logits_metadata(lens.view(-1, 1), 64, deep_gemm.get_num_sms())
    return k, t, lens, sched


def block_selection(x, lengths):
    from sglang.kernels.ops.attention.dsv4.candidate_mask_fused import mask_candidate_logits

    m, w = x.shape
    n = triton.cdiv(w, 8)
    assert x.dtype == torch.float32 and x.stride(-1) == 1 and lengths.is_contiguous() and w % 8 == 0
    # torch.amax and tl.max need not choose the same signed zero on ties.
    # Keep the ATen reduction and full width for the source, on the local rows.
    masked = mask_candidate_logits(x, lengths)
    maxima = masked.unflatten(-1, (-1, 8)).amax(dim=-1)
    last = (lengths[:, None] - 1) // 8
    maxima.masked_fill_(torch.arange(n, device=x.device) == last, torch.inf)
    # Preserve the original torch.topk width, sort semantics and mandatory newest block.
    top = maxima.topk(min(2048, n), dim=-1)
    ids = torch.where(top.values > -torch.inf, top.indices.to(torch.int32), n)
    return torch.sort(ids, dim=-1).values


def pack(x, lengths, keep):
    m, w = x.shape
    assert x.dtype == torch.float32 and x.stride(-1) == 1 and lengths.is_contiguous()
    assert keep.shape == (m, 2048) and keep.dtype == torch.int32 and keep.is_contiguous()
    result = x.new_empty((m, 16384))
    _pack[(m, 16)](x, lengths, keep, result, x.stride(0), w, keep.shape[1], 1024, num_warps=4)
    return result, lengths.clamp_max(16384)


def map_pages(selected, table, page_size, output, tp):
    assert table.stride(1) == 1 and output.is_contiguous() and selected.is_contiguous()
    _restore[(table.shape[0],)](
        selected, table, output, table.stride(0), page_size, table.shape[0] // tp, tp, 512, num_warps=4
    )


def prepare_shard(q, sf, weights, lengths, table, page_size, rank, world):
    from deep_gemm import get_num_sms, get_paged_mqa_logits_metadata

    # Keep the projected Q and head weight GEMMs at exactly their original M.
    # Slice packed rows, not heads. This preserves each head sum and balances
    # sequences with very different history lengths across TP ranks.
    q, sf, weights, lengths, table = (x[rank::world].contiguous() for x in (q, sf, weights, lengths, table))
    schedule = get_paged_mqa_logits_metadata(lengths.view(-1, 1), page_size, get_num_sms())
    return q, sf, weights, lengths, table, schedule


def forward(owner, layer, q, sf, weights, cache, md, core, parallel, platform):
    """Return True only if this invocation completed the whole index operation."""
    if MODE == "off" or not platform.is_sm120:
        return False
    import deep_gemm
    from sglang.srt.distributed import get_tp_group
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged, topk_transform_ragged_v2
    from sglang.srt.layers.attention.deepseek_v4_backend import two_level_decode_logits
    from sglang.srt.model_executor.runner_utils.capture_mode import get_capture_attention_variant

    idx = layer.indexer
    ratio = layer.compress_ratio
    out = core.sparse_page_indices(ratio)
    full_table = md.page_table
    lengths = md.compressed_seq_lens
    p = md.compressed_page_size
    rows = q.shape[0]
    shard = MODE.startswith("tp8")
    sparse = "sparse" in MODE
    compact = "compact" in MODE or sparse
    ordered = MODE.endswith("ordered")
    ragged = MODE.endswith("ragged") or ordered
    consumer = idx.uses_candidates and not idx.is_candidate_source
    if (
        core.sparse_raw_indices(ratio) is not None
        or not (shard or ragged or consumer or idx.is_candidate_source)
        or (idx.candidate_block_size, idx.candidate_topk_blocks, idx.index_topk) != (8, 2048, 512)
        or p != 64
        or out.shape != (rows, 512)
        or not out.is_contiguous()
        or tuple(q.shape[1:]) != (1, 32, 64)
        or lengths.shape != (rows,)
        or lengths.dtype != torch.int32
        or lengths.stride(0) != 1
        or full_table.stride(1) != 1
        or get_capture_attention_variant() is not None
        or (parallel.tp_size, parallel.attn_cp_size, parallel.attn_dp_size, parallel.pp_size) != (8, 8, 1, 1)
        or md.max_compressed_seq_len < 16384
        or rows < 8
        or rows % 8
        or rows > 384
    ):
        return False
    group = get_tp_group()
    assert group.world_size == 8
    key = (ratio, layer.layer_id, rows)
    if key not in SEEN:
        LOG.info(
            "METAINFER_DSV41_INDEX mode=%s layer=%s ratio=%s rows=%s width=%s shard=%s",
            MODE,
            layer.layer_id,
            ratio,
            rows,
            md.max_compressed_seq_len,
            shard,
        )
        SEEN.add(key)
    table = full_table
    schedule = md.deep_gemm_metadata
    if not shard and (
        md.rows_per_request != 1 or md.deep_gemm_indices is not None or isinstance(schedule, list)
    ):
        schedule = deep_gemm.get_paged_mqa_logits_metadata(lengths.view(-1, 1), p, deep_gemm.get_num_sms())
    world = 8 if shard else 1
    width = md.max_compressed_seq_len
    if sparse and consumer:
        # Only index-source 20 owns the C1 keys. Check the actual address on
        # every capture, so a different owner would make its own packed copy.
        q, sf, weights = (x[group.rank_in_group :: world].contiguous() for x in (q, sf, weights))
        buf = getattr(owner, "_dsv41_compact_k", None)
        if buf is None or buf[0] != cache.data_ptr():
            packed = sparse_cache(
                cache,
                full_table[group.rank_in_group :: world],
                lengths[group.rank_in_group :: world].contiguous(),
                owner.candidate_masks,
            )
            buf = owner._dsv41_compact_k = (cache.data_ptr(), packed)
        cache, table, lengths, schedule = buf[1]
        width = 16384
        if layer.layer_id == 36:
            owner._dsv41_compact_k = None
    elif shard:
        q, sf, weights, lengths, table, schedule = prepare_shard(
            q, sf, weights, lengths, table, p, group.rank_in_group, world
        )
    scores = deep_gemm.fp8_fp4_paged_mqa_logits(
        (q, sf), cache, weights, lengths.view(-1, 1), table, schedule, width, False
    )
    if compact:
        if idx.is_candidate_source:
            owner.candidate_masks = block_selection(scores, lengths)
            if sparse:
                owner._dsv41_compact_k = None
        elif consumer and not sparse:
            scores, lengths = pack(scores, lengths, owner.candidate_masks)
        elif consumer:
            assert scores.shape[1] == 16384
    else:
        scores, published = two_level_decode_logits(
            scores,
            lengths,
            is_candidate_source=idx.is_candidate_source,
            uses_candidates=idx.uses_candidates,
            topk_blocks=idx.candidate_topk_blocks,
            block_size=idx.candidate_block_size,
            published=owner.candidate_masks,
        )
        if published is not None:
            owner.candidate_masks = published
    if not shard and not consumer and not ragged:
        topk_transform_paged(scores, lengths, table, out, p, None)
        return True
    selected = out.new_empty((rows // world, 512))
    if ragged:
        topk_transform_ragged_v2(
            scores, lengths, out_offsets=torch.zeros_like(lengths), out_indices=selected, deterministic=True
        )
    else:
        topk_transform_paged(scores, lengths, table, torch.empty_like(selected), p, selected)
    if consumer:
        _remove_invalid[(rows // world,)](
            scores,
            selected,
            owner.candidate_masks if compact else selected,
            scores.stride(0),
            scores.shape[1],
            512,
            compact,
        )
    if ordered:
        _canonical[(rows // world,)](selected, num_warps=4)
    if shard:
        # Transfer logical positions, not local KV addresses.
        gathered = torch.empty_like(out)
        group.all_gather_into_tensor(gathered, selected)
        selected = gathered
    map_pages(selected, full_table, p, out, world)
    return True


def try_verify(owner, layer, inputs, parallel, platform):
    """Use native v1 query packing with the sharded target-verification indexer."""
    if MODE == "off" or parallel.attn_cp_size != 8 or not platform.is_sm120:
        return False
    from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import get_deep_gemm_decode_data
    from sglang.srt.model_executor.runner_utils.capture_mode import get_capture_attention_variant

    if inputs.indexer.is_candidate_source:
        owner.candidate_masks = None
        owner._dsv41_compact_k = None
    elif inputs.indexer.uses_candidates and not torch.is_tensor(owner.candidate_masks):
        # Fall back as a group if the source could not publish the compact table.
        return False

    rows = inputs.x.shape[0]
    if (
        rows < 8
        or rows % 8
        or rows > 384
        or get_capture_attention_variant() is not None
        or inputs.paged_metadata.max_compressed_seq_len < 16384
    ):
        return False
    data = get_deep_gemm_decode_data(inputs, owner.token_to_kv_pool)
    return forward(
        owner,
        layer,
        data.q_fp4,
        data.q_sf,
        data.weights,
        data.k_cache,
        inputs.paged_metadata,
        owner.forward_metadata.core_metadata,
        parallel,
        platform,
    )
