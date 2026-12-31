# Adapted from the pinned SGLang triton_sparse_mla.py fused kernel.
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
    _load_kv_group,
    _load_kv_tail,
    _G,
    _LOG2E,
    _FP8_MAX,
)


@triton.jit
def _quant_rows(x):
    scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1.0e-12) / 448.0
    return (x / scale[:, None]).to(tl.float8e4nv), scale


@triton.jit
def _pv(p, scale, v):
    # Fold each token's value scale into P before the reduction over tokens.
    weights, norm = _quant_rows(p * scale[None, :])
    return tl.dot(weights, v, out_dtype=tl.float32) * norm[:, None]


@triton.jit
def _hy4_prefill(
    q_nope_ptr,
    q_rope_ptr,
    kv_ptr,
    idx_ptr,
    topk_length_ptr,
    out_ptr,
    qk_scale,
    fp8_max,
    topk: tl.constexpr,
    H: tl.constexpr,
    KV_DIM: tl.constexpr,
    D_V: tl.constexpr,
    D_TAIL: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    STRIDE_QN_T,
    STRIDE_QN_H,
    STRIDE_QR_T,
    STRIDE_QR_H,
    USE_TOPK_LENGTH: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_I64_PAGE: tl.constexpr = True,
    PIPE_STAGES: tl.constexpr = 3,
    lse_out_ptr=None,
    STORE_LSE: tl.constexpr = False,
    # Set only when 0 <= topk_length <= topk and every index past it is -1,
    # as transform_index_page_table_dcp writes the DCP-localized table: the
    # tile count skips the clamp and the index load masks on the constexpr
    # topk, leaving the -1 tail to slot >= 0.
    TOPK_TAIL_INVALID: tl.constexpr = False,
    KV_SCALED: tl.constexpr = False,
    sink_ptr=None,
    HAS_SINK: tl.constexpr = False,
    SWAP: tl.constexpr = True,
):
    """Single-pass with head-block splitting. grid=(seq, head_blocks).

    HAS_SINK adds a per-head learnable sink logit (natural-log units, like the
    scaled scores) to the softmax denominator."""
    if SWAP:
        t = tl.program_id(1)
        pid_h = tl.program_id(0)
    else:
        t = tl.program_id(0)
        pid_h = tl.program_id(1)

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    dt = tl.arange(0, D_TAIL)
    g = tl.arange(0, _G)

    input_type = tl.float32
    qn_row = q_nope_ptr + t * STRIDE_QN_T + h_offs[:, None] * STRIDE_QN_H
    q0 = tl.load(qn_row + g[None, :], mask=h_mask[:, None], other=0.0).to(input_type)
    if NUM_GROUPS >= 2:
        q1 = tl.load(
            qn_row + (_G + g)[None, :],
            mask=h_mask[:, None],
            other=0.0,
        ).to(input_type)
    if NUM_GROUPS >= 3:
        q2 = tl.load(
            qn_row + (2 * _G + g)[None, :],
            mask=h_mask[:, None],
            other=0.0,
        ).to(input_type)
    if NUM_GROUPS >= 4:
        q3 = tl.load(
            qn_row + (3 * _G + g)[None, :],
            mask=h_mask[:, None],
            other=0.0,
        ).to(input_type)
    q_tail = tl.load(
        q_rope_ptr + t * STRIDE_QR_T + h_offs[:, None] * STRIDE_QR_H + dt[None, :],
        mask=h_mask[:, None],
        other=0.0,
    ).to(input_type)

    q0, qs0 = _quant_rows(q0)
    q1, qs1 = _quant_rows(q1)
    q2, qs2 = _quant_rows(q2)
    q3, qs3 = _quant_rows(q3)
    q_tail = q_tail.to(tl.bfloat16)
    neg_large = -3.4028234663852886e38
    m_i = tl.full((BLOCK_H,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    if NUM_GROUPS >= 2:
        acc1 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    if NUM_GROUPS >= 3:
        acc2 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    if NUM_GROUPS >= 4:
        acc3 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)

    k_offs = tl.arange(0, BLOCK_K)
    valid_topk = topk
    if TOPK_TAIL_INVALID:
        num_tiles = tl.cdiv(tl.load(topk_length_ptr + t), BLOCK_K)
    else:
        if USE_TOPK_LENGTH:
            valid_topk = tl.minimum(tl.maximum(tl.load(topk_length_ptr + t), 0), topk)
        num_tiles = tl.cdiv(valid_topk, BLOCK_K)

    for j in tl.range(0, num_tiles, num_stages=PIPE_STAGES):
        k_start = j * BLOCK_K
        k_pos = k_start + k_offs
        valid = k_pos < valid_topk

        slot = tl.load(idx_ptr + t * topk + k_pos, mask=valid, other=0)
        valid = valid & (slot >= 0)
        page = tl.where(valid, slot, 0)
        if USE_I64_PAGE:
            page = page.to(tl.int64)

        kv_base = kv_ptr + page[:, None] * KV_DIM
        sp = (kv_ptr + page * KV_DIM + D_V).to(tl.pointer_type(tl.float32))
        s0 = tl.load(sp + 0, mask=valid, other=0.0)
        kv0 = _load_kv_group(kv_base, valid, 0, D_V, False)
        scores = tl.dot(q0, tl.trans(kv0), out_dtype=tl.float32) * qs0[:, None] * s0[None, :]
        s1 = tl.load(sp + 1, mask=valid, other=0.0)
        kv1 = _load_kv_group(kv_base, valid, 1, D_V, False)
        scores += tl.dot(q1, tl.trans(kv1), out_dtype=tl.float32) * qs1[:, None] * s1[None, :]
        s2 = tl.load(sp + 2, mask=valid, other=0.0)
        kv2 = _load_kv_group(kv_base, valid, 2, D_V, False)
        scores += tl.dot(q2, tl.trans(kv2), out_dtype=tl.float32) * qs2[:, None] * s2[None, :]
        s3 = tl.load(sp + 3, mask=valid, other=0.0)
        kv3 = _load_kv_group(kv_base, valid, 3, D_V, False)
        scores += tl.dot(q3, tl.trans(kv3), out_dtype=tl.float32) * qs3[:, None] * s3[None, :]
        kv_tail = _load_kv_tail(kv_base, valid, D_V, D_TAIL, NUM_GROUPS, True)
        scores += tl.dot(q_tail, tl.trans(kv_tail))
        scores = scores * qk_scale
        scores = tl.where(valid[None, :], scores, neg_large)

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp2(m_i - m_new)
        p = tl.where(valid[None, :], tl.exp2(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        acc0 = acc0 * alpha[:, None] + _pv(p, s0, kv0)
        acc1 = acc1 * alpha[:, None] + _pv(p, s1, kv1)
        acc2 = acc2 * alpha[:, None] + _pv(p, s2, kv2)
        acc3 = acc3 * alpha[:, None] + _pv(p, s3, kv3)
        m_i = m_new

    denom = tl.maximum(l_i, 1.0e-30)
    inv_denom = 1.0 / denom
    if HAS_SINK:
        sink2 = tl.load(sink_ptr + h_offs, mask=h_mask, other=0.0) * 1.4426950408889634
        inv_denom = 1.0 / (denom + tl.exp2(sink2 - m_i))
    acc0 = tl.where(l_i[:, None] > 0.0, acc0 * inv_denom[:, None], 0.0)
    if NUM_GROUPS >= 2:
        acc1 = tl.where(l_i[:, None] > 0.0, acc1 * inv_denom[:, None], 0.0)
    if NUM_GROUPS >= 3:
        acc2 = tl.where(l_i[:, None] > 0.0, acc2 * inv_denom[:, None], 0.0)
    if NUM_GROUPS >= 4:
        acc3 = tl.where(l_i[:, None] > 0.0, acc3 * inv_denom[:, None], 0.0)

    if STORE_LSE:
        # Finite floor: the DCP merge weights an empty rank by exp2(lse - max),
        # so an all-masked row must not come back as -inf.
        lse = tl.where(l_i > 0.0, tl.log2(denom) + m_i, -1073741824.0)
        tl.store(lse_out_ptr + t * H + h_offs, lse, mask=h_mask)

    o_base = out_ptr + t * H * D_V
    tl.store(
        o_base + h_offs[:, None] * D_V + g[None, :],
        acc0.to(tl.bfloat16),
        mask=h_mask[:, None],
    )
    if NUM_GROUPS >= 2:
        tl.store(
            o_base + h_offs[:, None] * D_V + (_G + g)[None, :],
            acc1.to(tl.bfloat16),
            mask=h_mask[:, None],
        )
    if NUM_GROUPS >= 3:
        tl.store(
            o_base + h_offs[:, None] * D_V + (2 * _G + g)[None, :],
            acc2.to(tl.bfloat16),
            mask=h_mask[:, None],
        )
    if NUM_GROUPS >= 4:
        tl.store(
            o_base + h_offs[:, None] * D_V + (3 * _G + g)[None, :],
            acc3.to(tl.bfloat16),
            mask=h_mask[:, None],
        )


def launch(q, r, kv, idx, lengths, sink, scale, cfg):
    assert kv.dtype == torch.float8_e4m3fn and kv.shape[1:] == (1, 656) and kv.is_contiguous()
    rows, h, d = q.shape
    bh, bk, w, stages, swap = cfg
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    blocks = triton.cdiv(h, bh)
    grid = (blocks, rows) if swap else (rows, blocks)
    meta = _hy4_prefill[grid](
        q,
        r,
        kv,
        idx,
        lengths if lengths is not None else idx,
        out,
        float(scale) * _LOG2E,
        _FP8_MAX,
        idx.shape[-1],
        h,
        kv.shape[-1],
        d,
        r.shape[-1],
        4,
        q.stride(0),
        q.stride(1),
        r.stride(0),
        r.stride(1),
        USE_TOPK_LENGTH=lengths is not None,
        TOPK_TAIL_INVALID=lengths is not None,
        KV_SCALED=kv.shape[-1] == 656,
        BLOCK_H=bh,
        BLOCK_K=bk,
        USE_I64_PAGE=False,
        PIPE_STAGES=stages,
        sink_ptr=sink,
        HAS_SINK=True,
        SWAP=swap,
        num_warps=w,
        num_stages=2,
    )
    return out, meta
