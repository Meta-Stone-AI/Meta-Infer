"""SM120 packed KV decode. Partial storage and LSE reduction use the pinned SGLang ABI."""

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.dsa.hy4_native import _pv, _quant_rows, _hy4_prefill
from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
    _G,
    _LOG2E,
    _FP8_MAX,
    _load_kv_group,
    _load_kv_tail,
    _sparse_mla_reduce_kernel,
    _next_pow2,
    _cu_count,
    _kv_splits_heuristic,
)
from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import _get_splitk_bufs


@triton.jit
def _sparse_mla_split_k_kernel(
    q_nope_ptr,
    q_rope_ptr,
    kv_ptr,
    idx_ptr,
    lse_partial_ptr,
    acc_partial_ptr,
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
    STAGES: tl.constexpr,
    KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    topk_length_ptr=None,
    USE_TOPK_LENGTH: tl.constexpr = False,
    KV_SCALED: tl.constexpr = False,
):
    """Split-K partial kernel. grid=(seq, head_blocks, kv_splits)."""
    t = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_k = tl.program_id(2)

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
    if USE_TOPK_LENGTH:
        # The reduce reads all KV_SPLITS partials, so a split left with no tiles
        # must fall through and store an empty one rather than return early.
        valid_topk = tl.minimum(tl.maximum(tl.load(topk_length_ptr + t), 0), topk)
        num_tiles = tl.cdiv(valid_topk, BLOCK_K)
        tiles_per_segment = tl.cdiv(num_tiles, KV_SPLITS)
        tile_start = pid_k * tiles_per_segment
        tile_end = tl.minimum(tile_start + tiles_per_segment, num_tiles)
    else:
        tiles_per_segment = tl.cdiv(topk, KV_SPLITS * BLOCK_K)
        if pid_k * tiles_per_segment * BLOCK_K >= topk:
            return
        num_tiles = tl.cdiv(topk, BLOCK_K)
        tile_start = pid_k * tiles_per_segment
        tile_end = tl.minimum((pid_k + 1) * tiles_per_segment, num_tiles)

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
    for j in tl.range(tile_start, tile_end, num_stages=STAGES):
        k_start = j * BLOCK_K
        k_pos = k_start + k_offs
        valid = k_pos < topk
        if USE_TOPK_LENGTH:
            valid = k_pos < valid_topk

        slot = tl.load(idx_ptr + t * topk + k_pos, mask=valid, other=0)
        valid = valid & (slot >= 0)
        page = tl.where(valid, slot, 0)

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

    neg_large = -3.4028234663852886e38
    denom = tl.maximum(l_i, 1.0e-30)
    inv_denom = 1.0 / denom
    has_data = l_i > 0.0
    acc0 = tl.where(has_data[:, None], acc0 * inv_denom[:, None], 0.0)
    if NUM_GROUPS >= 2:
        acc1 = tl.where(has_data[:, None], acc1 * inv_denom[:, None], 0.0)
    if NUM_GROUPS >= 3:
        acc2 = tl.where(has_data[:, None], acc2 * inv_denom[:, None], 0.0)
    if NUM_GROUPS >= 4:
        acc3 = tl.where(has_data[:, None], acc3 * inv_denom[:, None], 0.0)

    lse = tl.where(has_data, tl.log2(l_i) + m_i, neg_large)

    H_padded = tl.cdiv(H, BLOCK_H) * BLOCK_H
    lse_base = t * KV_SPLITS * H_padded + pid_k * H_padded
    tl.store(lse_partial_ptr + lse_base + h_offs, lse, mask=h_mask)

    ap_base = t * KV_SPLITS * H_padded * D_V + pid_k * H_padded * D_V
    tl.store(
        acc_partial_ptr + ap_base + h_offs[:, None] * D_V + g[None, :],
        acc0.to(tl.bfloat16),
        mask=h_mask[:, None],
    )
    if NUM_GROUPS >= 2:
        tl.store(
            acc_partial_ptr + ap_base + h_offs[:, None] * D_V + (_G + g)[None, :],
            acc1.to(tl.bfloat16),
            mask=h_mask[:, None],
        )
    if NUM_GROUPS >= 3:
        tl.store(
            acc_partial_ptr + ap_base + h_offs[:, None] * D_V + (2 * _G + g)[None, :],
            acc2.to(tl.bfloat16),
            mask=h_mask[:, None],
        )
    if NUM_GROUPS >= 4:
        tl.store(
            acc_partial_ptr + ap_base + h_offs[:, None] * D_V + (3 * _G + g)[None, :],
            acc3.to(tl.bfloat16),
            mask=h_mask[:, None],
        )


def eligible(q, r, kv, idx, lengths, sink):
    b, h, d = q.shape
    return (
        0 < b <= 4096
        and d == 512
        and r.shape == (b, h, 64)
        and q.dtype == r.dtype == torch.bfloat16
        and q.stride(-1) == r.stride(-1) == 1
        and all(b * x.stride(0) + h * x.stride(1) + 512 < 2**31 for x in (q, r))
        and kv.dtype == torch.float8_e4m3fn
        and kv.shape[1:] == (1, 656)
        and kv.is_contiguous()
        and kv.numel() < 2**31
        and idx.dtype == torch.int32
        and idx.size(0) == b
        and (
            lengths is None
            or (lengths.shape == (b,) and lengths.is_contiguous() and lengths.dtype == torch.int32)
        )
        and sink is not None
        and sink.shape == (h,)
        and sink.is_contiguous()
        and sink.dtype == torch.float32
    )


def launch_decode(q, r, kv, idx, lengths, sink, scale, workspace, cfg=None):
    b, h, d = q.shape
    idx = idx.contiguous()
    width = idx.size(1)
    if cfg is None:
        # Keep enough CTAs in flight while limiting partial traffic on SWA.
        # 2176 has 68 tiles. Prefer equal segments for 1, 2 or 4 tiles/CTA.
        if b <= 4:
            splits = width // 32
        elif b <= 10:
            splits = 16 if width == 512 else width // 64
        elif b <= 28:
            splits = 8 if width == 512 else width // 128
        elif b <= 52:
            splits = 4 if width == 512 else 8
        elif b <= 100:
            splits = 4
        elif b <= 200:
            splits = 2
        else:
            splits = 1
        cfg = (splits, 4, 1 if splits == 1 else 2, 128)
    splits, warps, stages, chunk = cfg
    out = torch.empty((b, h, d), dtype=torch.bfloat16, device=q.device)
    length_ptr = idx if lengths is None else lengths
    params = dict(
        topk=width,
        H=h,
        KV_DIM=656,
        D_V=512,
        D_TAIL=64,
        NUM_GROUPS=4,
        STRIDE_QN_T=q.stride(0),
        STRIDE_QN_H=q.stride(1),
        STRIDE_QR_T=r.stride(0),
        STRIDE_QR_H=r.stride(1),
        BLOCK_H=16,
        BLOCK_K=32,
        KV_SCALED=True,
        USE_TOPK_LENGTH=lengths is not None,
        num_warps=warps,
        num_stages=2,
    )
    if splits == 1:
        meta = _hy4_prefill[(1, b)](
            q,
            r,
            kv,
            idx,
            length_ptr,
            out,
            float(scale) * _LOG2E,
            _FP8_MAX,
            USE_I64_PAGE=False,
            PIPE_STAGES=stages,
            sink_ptr=sink,
            HAS_SINK=True,
            SWAP=True,
            **params,
        )
        return out, meta, splits
    lse, part = _get_splitk_bufs(b, splits, 16, d, q.device, workspace)
    meta = _sparse_mla_split_k_kernel[(b, 1, splits)](
        q,
        r,
        kv,
        idx,
        lse,
        part,
        float(scale) * _LOG2E,
        _FP8_MAX,
        topk_length_ptr=length_ptr,
        KV_SPLITS=splits,
        STAGES=stages,
        **params,
    )
    tiles = triton.cdiv(width, splits * 32)
    active = splits if lengths is not None else triton.cdiv(width, tiles * 32)
    _sparse_mla_reduce_kernel[(b, h, d // chunk)](
        lse,
        part,
        out,
        H=h,
        D_V=d,
        KV_SPLITS=splits,
        ACTIVE_SPLITS=active,
        ACTIVE_SPLITS_POW2=_next_pow2(active),
        D_CHUNK=chunk,
        BLOCK_K=32,
        STORE_LSE=False,
        sink_ptr=sink,
        HAS_SINK=True,
        num_warps=4,
    )
    return out, meta, splits
