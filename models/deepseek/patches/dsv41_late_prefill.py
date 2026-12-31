"""Make the candidate readers of a full CP8 tail independent of history length.

L20 already published one Boolean block mask per local query, in request order.
Turn it into a sorted array of original block numbers. Gather the *exact* FP4
cache rows once for the four readers. Preserve the mandatory partial block and
remap both the raw and physical TopK indices back to the original layout.
"""

import json
from dataclasses import dataclass
from pathlib import Path
import torch
import triton
import triton.language as tl
from sglang.srt import dsv41_sparse_index

ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
MAX_BLOCKS = 2048
SENTINEL = 1 << 20
RANK_SAMPLES = set()


@triton.jit
def _ordered(MASK, DST, stride, n, BLOCK: tl.constexpr):
    # Exactly one output row per CTA. Non-overlapping writes in ascending column order.
    i = tl.program_id(0)
    total = 0
    for j in range(0, tl.cdiv(n, BLOCK)):
        off = j * BLOCK + tl.arange(0, BLOCK)
        bit = tl.load(MASK + i * stride + off, mask=off < n, other=0).to(tl.int32)
        idx = tl.cumsum(bit, axis=0) + total - 1
        tl.store(DST + i * 2048 + idx, off, mask=(bit != 0) & (idx < 2048))
        total += tl.sum(bit, axis=0)
    pad = tl.arange(0, 2048)
    tl.store(DST + i * 2048 + pad, 1048576, mask=pad >= total)


@triton.jit
def _gather(R2T, REQ, BUF, LEN, BIDS, K, T, TS: tl.constexpr, CAP: tl.constexpr, BS: tl.constexpr):
    row = tl.program_id(0)
    page = tl.program_id(1)
    ix = tl.arange(0, 64)
    block = tl.load(BIDS + row * 2048 + page * 8 + ix // 8)
    logical = block * 8 + ix % 8
    length = tl.load(LEN + row)
    req = tl.load(REQ + row // 16).to(tl.int64)
    slot = tl.load(R2T + req * TS + logical, mask=logical < length, other=0).to(tl.int64)
    loc = tl.where(slot < 0, slot + CAP, slot)
    live = (logical < length) & (loc >= 0) & (loc < CAP)
    src = loc // 64 * BS
    dst = row * 256 + page
    j = tl.arange(0, 16)
    val = tl.load(BUF + (src + loc % 64 * 16)[:, None] + j[None, :], mask=live[:, None], other=0)
    sf = tl.load(BUF + src + 1024 + loc % 64, mask=live, other=0)
    tl.store(K + dst * 1088 + ix[:, None] * 16 + j[None, :], val)
    tl.store(K + dst * 1088 + 1024 + ix, sf)
    tl.store(T + dst, dst)


@triton.jit
def _slots(SEL, REQ, R2T, P, RAW, TS: tl.constexpr):
    row = tl.program_id(0)
    offsets = row * 512 + tl.arange(0, 512)
    req = tl.load(REQ + row // 16).to(tl.int64)
    logical = tl.load(SEL + offsets)
    slot = tl.load(R2T + req * TS + logical, mask=(logical >= 0) & (logical < TS), other=-1)
    tl.store(P + offsets, slot)
    if RAW is not None:
        tl.store(RAW + offsets, logical)


def ordered(masks):
    b = len(masks)
    blocks = torch.empty((b * 16, 2048), dtype=torch.int32, device=masks[0].device)
    for i, mask in enumerate(masks):
        assert mask.shape[0] == 16 and mask.stride(1) == 1 and mask.dtype == torch.bool
        assert mask.shape[1] <= 131072
        _ordered[(16,)](mask, blocks[16 * i : 16 * i + 16], mask.stride(0), mask.shape[1], 1024, num_warps=8)
    return blocks


def prepare(r2t, req, buf, lens, blocks):
    import deep_gemm

    size = blocks.shape[0]
    assert size == req.shape[0] * 16 and blocks.shape[1] == 2048 and blocks.is_contiguous()
    assert r2t.ndim == 2 and r2t.stride(1) == 1 and req.ndim == 1 and req.is_contiguous()
    assert (
        buf.ndim == 2
        and buf.shape[1] == 64 * 68
        and buf.element_size() == 1
        and buf.stride(1) == 1
        and buf.stride(0) % 4 == 0
    )
    assert lens.is_contiguous() and lens.shape == (size,) and lens.dtype == torch.int32
    packed = buf.new_empty((size * 256, 64, 1, 68))
    table = lens.new_empty((size, 256))
    valid = lens.new_empty((size,))
    _gather[(size, 256)](
        r2t,
        req,
        buf.view(torch.int32),
        lens,
        blocks,
        packed.view(torch.int32),
        table,
        r2t.stride(0),
        buf.shape[0] * 64,
        buf.stride(0) // 4,
        num_warps=4,
    )
    dsv41_sparse_index._valid_k[(size,)](lens, blocks, valid, num_warps=4)
    plan = deep_gemm.get_paged_mqa_logits_metadata(valid.view(-1, 1), 64, deep_gemm.get_num_sms())
    return packed, table, valid, plan


def compute(q, sf, weights, prepared, blocks, r2t, req, page, raw):
    import deep_gemm
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2

    buf, table, lens, plan = prepared
    rows = q.shape[0]
    assert page.shape == (rows, 512) and page.is_contiguous()
    assert raw is None or (raw.is_contiguous() and raw.shape == page.shape)
    scores = deep_gemm.fp8_fp4_paged_mqa_logits(
        (q.view(rows, 1, 32, 64), sf.view(rows, 1, 32)),
        buf,
        weights,
        lens.view(-1, 1),
        table,
        plan,
        16384,
        False,
    )
    selection = torch.empty_like(page)
    topk_transform_ragged_v2(
        scores, lens, out_offsets=torch.zeros_like(lens), out_indices=selection, deterministic=True
    )
    dsv41_sparse_index._remove_invalid[(rows,)](scores, selection, blocks, scores.stride(0), 16384, 512, True)
    dsv41_sparse_index._canonical[(rows,)](selection, num_warps=4)
    _slots[(rows,)](selection, req, r2t, page, raw, r2t.stride(0), num_warps=4)
    return scores


@dataclass
class Case:
    req: torch.Tensor
    blocks: torch.Tensor
    level: int
    prepared: object = None
    address: object = None
    checking: bool = False
    rank: int = 0


def begin(model, attn, batch, parallel):
    from sglang.srt import dsv41_schedule, dsv41_tail_mlp as mlp

    level = dsv41_schedule.CONFIG.get("late", 0)
    attn._dsv41_late = None
    if (
        not level
        or not getattr(mlp.state, "active", False)
        or mlp.state.mode != "on"
        or not batch.forward_mode.is_extend_without_speculative()
        or parallel.pp_size != 1
        or parallel.dp_size != 1
        or model.end_layer != 40
        or attn.trtllm_attn
        or attn.token_to_kv_pool.request_window is not None
    ):
        return
    b = batch.batch_size
    u = attn.forward_metadata.core_attn_metadata
    t = attn.forward_metadata.late_layer_tail
    if (
        not 1 <= b <= 16
        or t is None
        or t.cp_metadata is None
        or tuple(t.local_lens_cpu) != (16,) * b
        or tuple(t.extend_seq_lens_cpu) != (128,) * b
        or not isinstance(attn.candidate_masks, list)
        or len(attn.candidate_masks) != b
        or not all(a.shape[0] == 16 and 0 < a.shape[1] <= 131072 for a in attn.candidate_masks)
        or u.c1_sparse_page_indices.shape != (b * 16, 512)
        or u.c1_sparse_raw_indices is None
        or not (u.c1_sparse_page_indices.is_contiguous() and u.c1_sparse_raw_indices.is_contiguous())
        or tuple(batch.req_pool_indices.shape) != (b,)
    ):
        return
    pool = attn.token_to_kv_pool
    if pool.get_index_k_page_size(1) != 64:
        return
    buf = pool.get_index_k_with_scale_buffer(20)
    if (
        buf.ndim != 2
        or buf.shape[1] != 64 * 68
        or buf.element_size() != 1
        or buf.stride(1) != 1
        or buf.stride(0) % 4
        or attn.req_to_token.stride(1) != 1
    ):
        return
    ptr = buf.data_ptr()
    for i in (24, 28, 32, 36):
        a = model.layers[i].self_attn
        if (
            a.compress_ratio != 1
            or a.compressor is not None
            or a.indexer is None
            or not a.indexer.uses_candidates
            or a.indexer.is_candidate_source
            or pool.get_index_k_with_scale_buffer(i).data_ptr() != ptr
        ):
            return
    attn._dsv41_late = Case(
        batch.req_pool_indices.contiguous(),
        ordered(attn.candidate_masks),
        level,
        checking=dsv41_schedule.diagnostic(ROOT / "prefill-check"),
        rank=parallel.attn_cp_rank,
    )


def source(attn, layer, x, q_lora, pos, batch):
    case = getattr(attn, "_dsv41_late", None)
    if case is None or layer.layer_id not in (24, 28, 32, 36):
        return False
    from sglang.srt import dsv41_prefill
    from sglang.kernels.ops.quantization.fp4_indexer_quant import quantize_fp4_indexer_tensor

    u = attn.forward_metadata.core_attn_metadata
    count = 16 * batch.batch_size
    x = x[:count]
    pos = pos[:count].to(torch.int64)
    q_lora = q_lora[:count]
    q, sf, w = dsv41_prefill.query(layer, x, q_lora, pos, quantize_fp4_indexer_tensor)
    cache = attn.token_to_kv_pool.get_index_k_with_scale_buffer(layer.layer_id)
    if case.prepared is None:
        assert layer.layer_id == 24
        case.prepared = prepare(
            attn.req_to_token, case.req, cache, (pos + 1).to(torch.int32).contiguous(), case.blocks
        )
        case.address = cache.data_ptr()
    assert case.address == cache.data_ptr()
    page = u.c1_sparse_page_indices
    raw = u.c1_sparse_raw_indices
    compute(q, sf, w, case.prepared, case.blocks, attn.req_to_token, case.req, page, raw)
    if case.checking:
        assert not torch.cuda.is_current_stream_capturing()
        saved = page.clone(), raw.clone()
        counts = [16] * batch.batch_size
        attn._low_ratio_index_topk_dense(
            layer, x, q_lora, pos, batch, torch.tensor(counts, device=x.device, dtype=torch.int32), counts
        )
        mismatches = [int((a != b).sum().item()) for a, b in zip(saved, (page, raw))]
        with (ROOT / f"late-{case.rank}.jsonl").open("a") as h:
            print(
                json.dumps(
                    dict(bs=batch.batch_size, layer=layer.layer_id, rows=page.shape[0], diff=mismatches)
                ),
                file=h,
            )
        # Shadow mode returns original indices; compare results off clock.
    return True
