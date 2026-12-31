# SPDX-License-Identifier: Apache-2.0
"""Step5 SM120 region scoring for the active worker role."""

from os import getenv as _step5_getenv
_step5_role = _step5_getenv("METAINFER_ROLE")
if _step5_role not in ("prefill", "decode"):
    raise RuntimeError("Step5 requires METAINFER_ROLE=prefill or METAINFER_ROLE=decode")
__doc__ = 'Fast SM120 FP8 multi-provider Step5 region scoring and 2-pass radix Top-512 selection.' if _step5_role == "prefill" else 'Fast SM120 FP8 multi-provider Step5 region scoring and 2-pass radix Top-512 selection.\n\nSupports both TP=4 (16 index heads -> 4 providers) and TP=8 (8 index heads -> 2 providers),\nsingle-request prefill, multi-request extend, and arbitrary-batch CUDA-Graph decode/verify.\n'

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.step5.selection_triton import launch as pack_regions


@triton.jit
def _unswizzle_ck_kernel(
    CompressedIndexKeys,
    ReqToToken,
    ReqSlotPtr,
    Positions,
    OutK,
    MAP_STRIDE: tl.constexpr,
    R,
    T_rows,
    CHECK_MAX_LIVE: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if CHECK_MAX_LIVE:
        ti = tl.arange(0, 32)
        pvals = tl.load(Positions + ti, ti < T_rows, other=0)
        max_live = tl.max(tl.maximum(pvals // 8, 0), axis=0)
        if max_live <= 512 or pid * BLOCK_R >= max_live:
            return
    req_slot = tl.load(ReqSlotPtr).to(tl.int64)
    regions = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    valid = regions < R
    token = tl.load(
        ReqToToken + req_slot * MAP_STRIDE + regions * 8, valid, other=0
    ).to(tl.int64)
    page, slot = token // 64, (token % 64) // 8
    ch = tl.arange(0, 256)
    offset = (
        page[:, None] * 2048
        + (ch[None, :] // 128) * 1024
        + slot[:, None] * 128
        + (((ch[None, :] % 128) // 16) ^ slot[:, None]) * 16
        + ch[None, :] % 16
    )
    packed = tl.load(CompressedIndexKeys + offset, valid[:, None], other=0)
    tl.store(OutK + regions[:, None] * 256 + ch[None, :], packed, valid[:, None])

if _step5_role == "prefill":


    @triton.jit
    def _score_fp8_all_providers_kernel(
        Q,  # [T_tile, 16, 256] float8_e4m3fn
        W,  # [T_tile, 16] float32 (already scaled)
        K_contig,  # [R, 256] uint8 (bitcast to float8e4nv)
        Positions,  # [T_tile] int32
        RowToReq,  # [T_tile] int32
        Out,  # [4, T_tile, R] float32
        T_rows,
        R,
        BLOCK_Q: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        # Reuse each contiguous key tile across nearby query tiles.
        pid = tl.program_id(0)
        n_q = tl.cdiv(T_rows, BLOCK_Q)
        n_r = tl.cdiv(R, BLOCK_R)
        base = (pid // (4 * n_r)) * 4
        chunk = tl.minimum(n_q - base, 4)
        local = pid % (4 * n_r)
        q_blk = (base + local % chunk).to(tl.int64)
        r_blk = (local // chunk).to(tl.int64)
        q_rows = q_blk * BLOCK_Q + tl.arange(0, BLOCK_Q)
        q_valid = q_rows < T_rows
        req = tl.load(RowToReq + q_rows, q_valid, other=0)
        pos = tl.load(Positions + q_rows, q_valid, other=0)
        live = tl.where(q_valid & (req > 0), tl.maximum(pos // 8, 0), 0)
        max_live = tl.max(live, axis=0)

        # _topk512_radix_kernel and _pack_regions skip rows with live <= 512 and
        # never read columns >= live, so out-of-range tiles can exit immediately.
        if max_live <= 512 or r_blk * BLOCK_R >= max_live:
            return

        regions = r_blk * BLOCK_R + tl.arange(0, BLOCK_R)
        r_valid = regions < R

        heads = tl.arange(0, BLOCK_Q * 16)
        m_q = q_blk * BLOCK_Q + heads // 16
        m_h = heads % 16
        m_valid = m_q < T_rows
        m_base = (m_q[:, None] * 16 + m_h[:, None]) * 256
        k_base = regions[None, :] * 256
        weights = tl.load(W + m_q * 16 + m_h, m_valid, other=0.0)
        partial = tl.full((BLOCK_Q * 16, BLOCK_R), 0, tl.float32)
        for begin in range(0, 256, 64):
            ch = begin + tl.arange(0, 64)
            k_u8 = tl.load(K_contig + k_base + ch[:, None], r_valid[None, :], other=0)
            k_fp8 = k_u8.to(tl.float8e4nv, bitcast=True)
            q = tl.load(Q + m_base + ch[None, :], m_valid[:, None], other=0.0)
            partial = tl.dot(q, k_fp8, partial)
        product = tl.maximum(partial, 0.0) * weights[:, None]
        scores = tl.sum(tl.reshape(product, (BLOCK_Q, 4, 4, BLOCK_R)), 2)
        provider = tl.arange(0, 4)
        valid = regions[None, :] < live[:, None]
        scores = tl.where(valid[:, None, :], scores, -float("inf"))
        output = (q_rows[:, None, None] + provider[None, :, None] * T_rows) * R
        tl.store(Out + output + regions[None, None, :], scores,
                 q_valid[:, None, None] & r_valid[None, None, :])


    @triton.jit
    def _score_order_prefix(value):
        bits = value.to(tl.uint32, bitcast=True)
        bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
        return tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000) >> 16


    @triton.jit
    def _candidate_scores_kernel(
        Scores, Positions, RowToReq, KeyBuffer, Counts, cur_t, R,
        SAMPLE: tl.constexpr, TARGET: tl.constexpr, CAPACITY: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        q = row % cur_t
        req = tl.load(RowToReq + q).to(tl.int32)
        pos = tl.load(Positions + q).to(tl.int32)
        live = tl.minimum(tl.where(req > 0, tl.maximum(pos // 8, 0), 0), R)
        if live < 4096:
            tl.store(Counts + row, 0)
            return

        base = Scores + row.to(tl.int64) * R
        # Estimate a cutoff. Keeping every score above the cutoff preserves the top 512.
        rank = tl.arange(0, SAMPLE)
        start = rank * live // SAMPLE
        stop = (rank + 1) * live // SAMPLE
        draw = (rank.to(tl.uint32) * 0x9e3779b1 + row.to(tl.uint32) * 0x85ebca6b)
        sample_ids = start + (draw % (stop - start).to(tl.uint32)).to(tl.int32)
        sample = _score_order_prefix(tl.load(base + sample_ids))
        sample = tl.sort(sample, descending=True)
        pct = tl.minimum(tl.maximum((TARGET * SAMPLE) // live, 1), SAMPLE - 1)
        cutoff = tl.max(tl.where(rank == pct, sample, 0), axis=0)

        offs = tl.arange(0, BLOCK)
        output = KeyBuffer + row.to(tl.int64) * CAPACITY
        n = 0
        tile = 0
        while (tile < live) & (n <= CAPACITY):
            ids = tile + offs
            vals = _score_order_prefix(tl.load(base + ids, ids < live, other=0.0))
            keep = (ids < live) & (vals >= cutoff)
            dest = n + tl.cumsum(keep.to(tl.int32), axis=0) - 1
            key = (vals << 16) | (65535 - ids).to(tl.uint32)
            tl.store(output + dest, key, keep & (dest < CAPACITY))
            n += tl.sum(keep.to(tl.int32), axis=0)
            tile += BLOCK
        tl.store(Counts + row, n)


    @triton.jit
    def _topk512_radix_kernel(
        Scores,      # [4 * cur_t, R] float32
        Positions,   # [cur_t] int32
        RowToReq,    # [cur_t] int32
        OutIdx,      # [4, total_rows, 512] int32 (written at OutIdx[p, start + q])
        cur_t,
        total_rows,
        start_row,
        R,
        Keys,
        KeyCounts,
        CAPACITY: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        p = row // cur_t
        q = row % cur_t
        req = tl.load(RowToReq + q).to(tl.int32)
        pos = tl.load(Positions + q).to(tl.int32)
        live = tl.where(req > 0, tl.maximum(pos // 8, 0), 0)
        live = tl.minimum(live, R)
        if live <= 512:
            return

        if CAPACITY:
            # Use the full radix selection if the cutoff admits too few or too many regions.
            n = tl.load(KeyCounts + row)
            if n >= 512 and n <= CAPACITY:
                ids = tl.arange(0, CAPACITY)
                keys = tl.load(Keys + row * CAPACITY + ids, ids < n, other=0)
                ordered = tl.sort(keys, descending=True)
                out_base = OutIdx + (p * total_rows + start_row + q) * 512
                tl.store(out_base + ids, (65535 - (ordered & 0xFFFF)).to(tl.int32), ids < 512)
                return

        base = Scores + row * R
        offs = tl.arange(0, BLOCK)
        bins = tl.arange(0, 256)

        # Pass 1: 256-bin histogram on top 8 bits of monotonic uint32
        hist0 = tl.zeros((256,), dtype=tl.int32)
        for start in range(0, live, BLOCK):
            c = start + offs
            m = c < live
            val = tl.load(base + c, m, other=-float("inf"))
            u = val.to(tl.uint32, bitcast=True)
            u = tl.where((u & 0x7FFFFFFF) == 0, 0, u)
            ord_u = tl.where((u & 0x80000000) != 0, ~u, u ^ 0x80000000)
            b = ((ord_u >> 24) & 0xFF).to(tl.int32)
            hist0 += tl.histogram(b, 256, mask=m)

        csum0 = tl.cumsum(hist0, axis=0)
        total0 = tl.sum(hist0, axis=0)
        gt0 = total0 - csum0
        ge0 = gt0 + hist0
        b0 = tl.max(tl.where(ge0 >= 512, bins, 0), axis=0)
        gt_b0 = tl.sum(tl.where(bins == b0, gt0, 0), axis=0)
        need_from_b0 = 512 - gt_b0

        # Pass 2: 256-bin histogram on bits 16..23 for elements in bin b0
        hist1 = tl.zeros((256,), dtype=tl.int32)
        for start in range(0, live, BLOCK):
            c = start + offs
            m = c < live
            val = tl.load(base + c, m, other=-float("inf"))
            u = val.to(tl.uint32, bitcast=True)
            u = tl.where((u & 0x7FFFFFFF) == 0, 0, u)
            ord_u = tl.where((u & 0x80000000) != 0, ~u, u ^ 0x80000000)
            hi = ((ord_u >> 24) & 0xFF).to(tl.int32)
            mid = ((ord_u >> 16) & 0xFF).to(tl.int32)
            hist1 += tl.histogram(mid, 256, mask=m & (hi == b0))

        csum1 = tl.cumsum(hist1, axis=0)
        total1 = tl.sum(hist1, axis=0)
        gt1 = total1 - csum1
        ge1 = gt1 + hist1
        b1 = tl.max(tl.where(ge1 >= need_from_b0, bins, 0), axis=0)
        gt_b1 = tl.sum(tl.where(bins == b1, gt1, 0), axis=0)

        thresh16 = ((b0 << 8) | b1).to(tl.uint32)
        strict_cnt = gt_b0 + gt_b1

        # Pass 3: scatter selected region IDs into OutIdx[p, start_row + q, 0..511]
        out_base = OutIdx + (p * total_rows + (start_row + q)) * 512
        pos_gt = 0
        pos_eq = strict_cnt
        for start in range(0, live, BLOCK):
            c = start + offs
            m = c < live
            val = tl.load(base + c, m, other=-float("inf"))
            u = val.to(tl.uint32, bitcast=True)
            u = tl.where((u & 0x7FFFFFFF) == 0, 0, u)
            ord_u = tl.where((u & 0x80000000) != 0, ~u, u ^ 0x80000000)
            top16 = ord_u >> 16

            is_gt = m & (top16 > thresh16)
            gt_i = is_gt.to(tl.int32)
            gt_off = pos_gt + tl.cumsum(gt_i, axis=0) - 1
            tl.store(out_base + gt_off, c.to(tl.int32), mask=is_gt & (gt_off < 512))
            pos_gt += tl.sum(gt_i, axis=0)

            is_eq = m & (top16 == thresh16)
            eq_i = is_eq.to(tl.int32)
            eq_off = pos_eq + tl.cumsum(eq_i, axis=0) - 1
            tl.store(out_base + eq_off, c.to(tl.int32), mask=is_eq & (eq_off < 512))
            pos_eq += tl.sum(eq_i, axis=0)


    def step5_select_regions_sm120_4prov(
        *,
        index_q: torch.Tensor,  # [T, 16, 256] bf16 or fp8
        index_weights: torch.Tensor,  # [T, 16] bf16 or fp32
        compressed_index_keys: torch.Tensor,  # [pages, 8, 1, 256] uint8
        req_to_token: torch.Tensor,
        request_slot_ptr: torch.Tensor,  # 1-element tensor holding live request slot
        row_to_req: torch.Tensor,
        positions: torch.Tensor,
        score_width: int,
        scoring_weight_scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = index_q.shape[0]
        device = index_q.device
        packed = torch.empty((4, rows, 513), dtype=torch.int64, device=device)
        counts = torch.empty((4, rows), dtype=torch.int32, device=device)
        lengths = torch.empty((4, rows), dtype=torch.int32, device=device)
        if rows == 0:
            return packed, counts, lengths

        positions_4 = positions.unsqueeze(0).expand(4, -1).reshape(-1).contiguous()
        row_to_req_4 = row_to_req.unsqueeze(0).expand(4, -1).reshape(-1).contiguous()
        ids_4 = torch.empty((4 * rows, 513), dtype=torch.int32, device=device)

        if score_width <= 512:
            pack_regions(
                ids_4,
                positions_4,
                row_to_req_4,
                ids_4,
                counts.view(-1),
                selected_k=0,
                req_to_token=req_to_token,
                packed=packed.view(-1, 513),
                causal_lengths=lengths.view(-1),
            )
            return packed, counts, lengths

        # Unswizzle compressed keys ONCE for all 4 providers and all tiles.
        k_contig = torch.empty((score_width, 256), dtype=torch.uint8, device=device)
        _unswizzle_ck_kernel[(triton.cdiv(score_width, 32),)](
            compressed_index_keys,
            req_to_token,
            request_slot_ptr,
            positions,
            k_contig,
            req_to_token.stride(0),
            score_width,
            rows,
            rows <= 32,
            32,
            num_warps=4,
        )

        q_fp8 = (
            index_q
            if index_q.dtype == torch.float8_e4m3fn and index_q.is_contiguous()
            else index_q.to(torch.float8_e4m3fn).contiguous()
        )
        w_f32 = (
            index_weights.float() * scoring_weight_scale
            if scoring_weight_scale is not None
            else index_weights.float()
        ).contiguous()

        # Cap temporary score buffer at ~1 GiB (256M fp32 elements) so 2048 rows x 32K fits in 1 tile.
        max_elems = 256 * 1024 * 1024
        max_tile_t = max(16, (max_elems // (4 * score_width)) // 16 * 16)
        tile_t = min(rows, max_tile_t)
        score_buf = torch.empty(4 * tile_t * score_width, dtype=torch.float32, device=device)
        topk_indices = torch.empty((4, rows, 512), dtype=torch.int32, device=device)

        use_candidates = rows >= 128 and 8192 <= score_width <= 65536
        if use_candidates:
            key_buf = torch.empty((4 * tile_t, 2048), dtype=torch.uint32, device=device)
            key_counts = torch.empty(4 * tile_t, dtype=torch.int32, device=device)
        else:
            key_buf = key_counts = None

        for start in range(0, rows, tile_t):
            end = min(start + tile_t, rows)
            cur_t = end - start
            cur_scores = score_buf[: 4 * cur_t * score_width].view(4, cur_t, score_width)
            _score_fp8_all_providers_kernel[
                (triton.cdiv(cur_t, 8) * triton.cdiv(score_width, 128),)
            ](
                q_fp8[start:end],
                w_f32[start:end],
                k_contig,
                positions[start:end],
                row_to_req[start:end],
                cur_scores,
                cur_t,
                score_width,
                8,
                128,
                num_warps=4,
                num_stages=2,
            )
            if use_candidates:
                _candidate_scores_kernel[(4 * cur_t,)](
                    cur_scores, positions[start:end], row_to_req[start:end],
                    key_buf, key_counts, cur_t, score_width,
                    512, 1024, 2048, 2048, num_warps=4,
                )
            _topk512_radix_kernel[(4 * cur_t,)](
                cur_scores,
                positions[start:end],
                row_to_req[start:end],
                topk_indices,
                cur_t,
                rows,
                start,
                score_width,
                key_buf,
                key_counts,
                2048 if use_candidates else 0,
                2048,
                num_warps=4,
            )

        pack_regions(
            topk_indices.view(4 * rows, 512),
            positions_4,
            row_to_req_4,
            ids_4,
            counts.view(-1),
            selected_k=512,
            req_to_token=req_to_token,
            packed=packed.view(-1, 513),
            causal_lengths=lengths.view(-1),
        )
        return packed, counts, lengths
else:


    @triton.jit
    def _score_fp8_all_providers_kernel(
        Q,  # [T_tile, NUM_PROVIDERS * 4, 256] float8_e4m3fn
        W,  # [T_tile, NUM_PROVIDERS * 4] float32 (already scaled)
        K_contig,  # [R, 256] uint8 (bitcast to float8e4nv)
        Positions,  # [T_tile] int32
        RowToReq,  # [T_tile] int32
        Out,  # [NUM_PROVIDERS, T_tile, R] float32
        T_rows,
        R,
        NUM_PROVIDERS: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        q_blk = tl.program_id(0).to(tl.int64)
        r_blk = tl.program_id(1).to(tl.int64)
        q_rows = q_blk * BLOCK_Q + tl.arange(0, BLOCK_Q)
        q_valid = q_rows < T_rows
        req = tl.load(RowToReq + q_rows, q_valid, other=0)
        pos = tl.load(Positions + q_rows, q_valid, other=0)
        live = tl.where(q_valid & (req > 0), tl.maximum(pos // 8, 0), 0)
        max_live = tl.max(live, axis=0)

        # _topk512_radix_kernel and _pack_regions skip rows with live <= 512 and
        # never read columns >= live, so out-of-range tiles can exit immediately.
        if max_live <= 512 or r_blk * BLOCK_R >= max_live:
            return

        regions = r_blk * BLOCK_R + tl.arange(0, BLOCK_R)
        r_valid = regions < R

        ch = tl.arange(0, 256)
        k_u8 = tl.load(
            K_contig + regions[None, :] * 256 + ch[:, None], r_valid[None, :], other=0
        )
        k_fp8 = k_u8.to(tl.float8e4nv, bitcast=True)

        m_idx = tl.arange(0, BLOCK_Q * 4)
        m_q = q_blk * BLOCK_Q + m_idx // 4
        m_h = m_idx % 4
        m_valid = m_q < T_rows
        h4 = tl.arange(0, 4)
        total_heads: tl.constexpr = NUM_PROVIDERS * 4

        for p in tl.static_range(NUM_PROVIDERS):
            q_tile = tl.load(
                Q + (m_q[:, None] * total_heads + (p * 4 + m_h[:, None])) * 256 + ch[None, :],
                m_valid[:, None],
                other=0.0,
            )
            w_tile = tl.load(
                W + q_rows[:, None] * total_heads + (p * 4 + h4[None, :]),
                q_valid[:, None],
                other=0.0,
            )
            prod = tl.dot(q_tile, k_fp8)
            prod = tl.maximum(prod, 0.0) * tl.reshape(w_tile, (BLOCK_Q * 4, 1))
            score = tl.sum(tl.reshape(prod, (BLOCK_Q, 4, BLOCK_R)), axis=1)
            valid_cell = regions[None, :] < live[:, None]
            score = tl.where(valid_cell, score, -float("inf"))
            tl.store(
                Out + (p * T_rows + q_rows[:, None]) * R + regions[None, :],
                score,
                q_valid[:, None] & r_valid[None, :],
            )


    @triton.jit
    def _score_fp8_fused_decode_kernel(
        Q,  # [B * WIDTH, NUM_PROVIDERS * 4, 256] float8_e4m3fn
        W_ptr,  # [B * WIDTH, NUM_PROVIDERS * 4] float32 (already scaled)
        CompressedIndexKeys,  # [pages, 8, 1, 256] uint8
        ReqToToken,  # [num_slots, MAP_STRIDE] int32/int64
        Positions,  # [B * WIDTH] int32
        RowToReq,  # [B * WIDTH] int32
        Out,  # [NUM_PROVIDERS, B * WIDTH, R] float32
        total_rows,
        R,
        MAP_STRIDE: tl.constexpr,
        WIDTH: tl.constexpr,  # 1 (decode) or 4 (MTP verify)
        NUM_PROVIDERS: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused swizzled-K gather + FP8 multi-provider scoring for arbitrary batch_size B.

    Grid: (B, cdiv(R, BLOCK_R)). Each CTA handles 1 request (WIDTH rows, all sharing
    the same req_slot). Tiles beyond that request's live region count exit immediately
    without touching HBM, making 1M-context CUDA Graphs fast for short/medium prompts.
    """
        b = tl.program_id(0).to(tl.int64)
        r_blk = tl.program_id(1).to(tl.int64)

        W_PAD: tl.constexpr = 4  # W_PAD * 4 == 16 for exact FP8 Tensor Core M=16
        w_idx = tl.arange(0, W_PAD)
        w_valid = w_idx < WIDTH
        q_rows = b * WIDTH + w_idx

        req_vec = tl.load(RowToReq + q_rows, w_valid, other=0)
        pos_vec = tl.load(Positions + q_rows, w_valid, other=0)
        live = tl.where(w_valid & (req_vec > 0), tl.maximum(pos_vec // 8, 0), 0)
        max_live = tl.max(live, axis=0)

        if max_live <= 512 or r_blk * BLOCK_R >= max_live:
            return

        req_slot = tl.load(RowToReq + b * WIDTH).to(tl.int64)
        regions = r_blk * BLOCK_R + tl.arange(0, BLOCK_R)
        r_valid = (regions < R) & (regions < max_live)

        token = tl.load(
            ReqToToken + req_slot * MAP_STRIDE + regions * 8, r_valid, other=0
        ).to(tl.int64)
        page, slot = token // 64, (token % 64) // 8
        ch = tl.arange(0, 256)
        offset = (
            page[None, :] * 2048
            + (ch[:, None] // 128) * 1024
            + slot[None, :] * 128
            + (((ch[:, None] % 128) // 16) ^ slot[None, :]) * 16
            + ch[:, None] % 16
        )
        k_u8 = tl.load(CompressedIndexKeys + offset, r_valid[None, :], other=0)
        k_fp8 = k_u8.to(tl.float8e4nv, bitcast=True)

        m_idx = tl.arange(0, W_PAD * 4)
        m_w = m_idx // 4
        m_h = m_idx % 4
        m_valid = m_w < WIDTH
        h4 = tl.arange(0, 4)
        total_heads: tl.constexpr = NUM_PROVIDERS * 4
        r_store_valid = regions < R

        for p in tl.static_range(NUM_PROVIDERS):
            q_tile = tl.load(
                Q + ((b * WIDTH + m_w[:, None]) * total_heads + (p * 4 + m_h[:, None])) * 256 + ch[None, :],
                m_valid[:, None],
                other=0.0,
            )
            w_tile = tl.load(
                W_ptr + q_rows[:, None] * total_heads + (p * 4 + h4[None, :]),
                w_valid[:, None],
                other=0.0,
            )
            prod = tl.dot(q_tile, k_fp8)
            prod = tl.maximum(prod, 0.0) * tl.reshape(w_tile, (W_PAD * 4, 1))
            score = tl.sum(tl.reshape(prod, (W_PAD, 4, BLOCK_R)), axis=1)
            valid_cell = regions[None, :] < live[:, None]
            score = tl.where(valid_cell, score, -float("inf"))
            tl.store(
                Out + (p * total_rows + q_rows[:, None]) * R + regions[None, :],
                score,
                w_valid[:, None] & r_store_valid[None, :],
            )


    @triton.jit
    def _score_fp8_fused_multireq_kernel(
        Q,  # [cur_t, NUM_PROVIDERS * 4, 256] float8_e4m3fn
        W_ptr,  # [cur_t, NUM_PROVIDERS * 4] float32 (already scaled)
        CompressedIndexKeys,  # [pages, 8, 1, 256] uint8
        ReqToToken,  # [num_slots, MAP_STRIDE] int32/int64
        Positions,  # [cur_t] int32
        RowToReq,  # [cur_t] int32
        Out,  # [NUM_PROVIDERS, cur_t, R] float32
        cur_t,
        R,
        MAP_STRIDE: tl.constexpr,
        NUM_PROVIDERS: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused swizzled-K gather + FP8 scoring for multi-request EXTEND batches.

    Grid: (cdiv(cur_t, 4), cdiv(R, BLOCK_R)). Each CTA processes 4 query rows.
    If all active rows in the 4-row block belong to the same request (>99% of blocks),
    loads K once and runs Tensor Core FP8 GEMM for all providers. Boundary blocks
    spanning >1 request fall back cleanly per distinct row inside the same kernel.
    """
        q_blk = tl.program_id(0).to(tl.int64)
        r_blk = tl.program_id(1).to(tl.int64)

        W_PAD: tl.constexpr = 4
        w_idx = tl.arange(0, W_PAD)
        q_rows = q_blk * W_PAD + w_idx
        q_valid = q_rows < cur_t

        req_vec = tl.load(RowToReq + q_rows, q_valid, other=0)
        pos_vec = tl.load(Positions + q_rows, q_valid, other=0)
        live = tl.where(q_valid & (req_vec > 0), tl.maximum(pos_vec // 8, 0), 0)
        max_live = tl.max(live, axis=0)

        if max_live <= 512 or r_blk * BLOCK_R >= max_live:
            return

        # Check whether all active (live > 512) rows share a single req_slot.
        active = q_valid & (live > 512)
        active_req_max = tl.max(tl.where(active, req_vec, 0), axis=0)
        active_req_min = tl.min(tl.where(active, req_vec, 2147483647), axis=0)

        regions = r_blk * BLOCK_R + tl.arange(0, BLOCK_R)
        r_store_valid = regions < R
        ch = tl.arange(0, 256)
        h4 = tl.arange(0, 4)
        total_heads: tl.constexpr = NUM_PROVIDERS * 4

        if active_req_min == active_req_max:
            req_slot = active_req_max.to(tl.int64)
            r_valid = (regions < R) & (regions < max_live)
            token = tl.load(
                ReqToToken + req_slot * MAP_STRIDE + regions * 8, r_valid, other=0
            ).to(tl.int64)
            page, slot = token // 64, (token % 64) // 8
            offset = (
                page[None, :] * 2048
                + (ch[:, None] // 128) * 1024
                + slot[None, :] * 128
                + (((ch[:, None] % 128) // 16) ^ slot[None, :]) * 16
                + ch[:, None] % 16
            )
            k_u8 = tl.load(CompressedIndexKeys + offset, r_valid[None, :], other=0)
            k_fp8 = k_u8.to(tl.float8e4nv, bitcast=True)

            m_idx = tl.arange(0, W_PAD * 4)
            m_q = q_blk * W_PAD + m_idx // 4
            m_h = m_idx % 4
            m_valid = m_q < cur_t

            for p in tl.static_range(NUM_PROVIDERS):
                q_tile = tl.load(
                    Q + (m_q[:, None] * total_heads + (p * 4 + m_h[:, None])) * 256 + ch[None, :],
                    m_valid[:, None],
                    other=0.0,
                )
                w_tile = tl.load(
                    W_ptr + q_rows[:, None] * total_heads + (p * 4 + h4[None, :]),
                    q_valid[:, None],
                    other=0.0,
                )
                prod = tl.dot(q_tile, k_fp8)
                prod = tl.maximum(prod, 0.0) * tl.reshape(w_tile, (W_PAD * 4, 1))
                score = tl.sum(tl.reshape(prod, (W_PAD, 4, BLOCK_R)), axis=1)
                valid_cell = regions[None, :] < live[:, None]
                score = tl.where(valid_cell, score, -float("inf"))
                tl.store(
                    Out + (p * cur_t + q_rows[:, None]) * R + regions[None, :],
                    score,
                    q_valid[:, None] & r_store_valid[None, :],
                )
        else:
            # Rare request-boundary block (at most B - 1 blocks per batch): compute row-by-row.
            for j in tl.static_range(W_PAD):
                row_id = q_blk * W_PAD + j
                if row_id < cur_t:
                    r_req = tl.load(RowToReq + row_id).to(tl.int64)
                    r_pos = tl.load(Positions + row_id).to(tl.int32)
                    r_live = tl.where(r_req > 0, tl.maximum(r_pos // 8, 0), 0)
                    if r_live > 512 and r_blk * BLOCK_R < r_live:
                        r_valid = (regions < R) & (regions < r_live)
                        token = tl.load(
                            ReqToToken + r_req * MAP_STRIDE + regions * 8, r_valid, other=0
                        ).to(tl.int64)
                        page, slot = token // 64, (token % 64) // 8
                        offset = (
                            page[None, :] * 2048
                            + (ch[:, None] // 128) * 1024
                            + slot[None, :] * 128
                            + (((ch[:, None] % 128) // 16) ^ slot[None, :]) * 16
                            + ch[:, None] % 16
                        )
                        k_u8 = tl.load(CompressedIndexKeys + offset, r_valid[None, :], other=0)
                        k_f32 = k_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)  # [256, BLOCK_R]
                        for p in tl.static_range(NUM_PROVIDERS):
                            acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
                            for h_off in tl.static_range(4):
                                q_vec = tl.load(
                                    Q + (row_id * total_heads + p * 4 + h_off) * 256 + ch
                                ).to(tl.float32)
                                w_val = tl.load(W_ptr + row_id * total_heads + p * 4 + h_off)
                                dot_r = tl.sum(q_vec[:, None] * k_f32, axis=0)
                                acc += tl.maximum(dot_r, 0.0) * w_val
                            score_r = tl.where(regions < r_live, acc, -float("inf"))
                            tl.store(
                                Out + (p * cur_t + row_id) * R + regions,
                                score_r,
                                r_store_valid,
                            )


    @triton.jit
    def _topk512_radix_kernel(
        Scores,      # [NUM_PROVIDERS * cur_t, R] float32
        Positions,   # [cur_t] int32
        RowToReq,    # [cur_t] int32
        OutIdx,      # [NUM_PROVIDERS, total_rows, 512] int32 (written at OutIdx[p, start + q])
        cur_t,
        total_rows,
        start_row,
        R,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        p = row // cur_t
        q = row % cur_t
        req = tl.load(RowToReq + q).to(tl.int32)
        pos = tl.load(Positions + q).to(tl.int32)
        live = tl.where(req > 0, tl.maximum(pos // 8, 0), 0)
        live = tl.minimum(live, R)
        if live <= 512:
            return

        base = Scores + row * R
        offs = tl.arange(0, BLOCK)
        bins = tl.arange(0, 256)

        # Pass 1: 256-bin histogram on top 8 bits of monotonic uint32
        hist0 = tl.zeros((256,), dtype=tl.int32)
        for start in range(0, live, BLOCK):
            c = start + offs
            m = c < live
            val = tl.load(base + c, m, other=-float("inf"))
            u = val.to(tl.uint32, bitcast=True)
            u = tl.where((u & 0x7FFFFFFF) == 0, 0, u)
            ord_u = tl.where((u & 0x80000000) != 0, ~u, u ^ 0x80000000)
            b = ((ord_u >> 24) & 0xFF).to(tl.int32)
            hist0 += tl.histogram(b, 256, mask=m)

        csum0 = tl.cumsum(hist0, axis=0)
        total0 = tl.sum(hist0, axis=0)
        gt0 = total0 - csum0
        ge0 = gt0 + hist0
        b0 = tl.max(tl.where(ge0 >= 512, bins, 0), axis=0)
        gt_b0 = tl.sum(tl.where(bins == b0, gt0, 0), axis=0)
        need_from_b0 = 512 - gt_b0

        # Pass 2: 256-bin histogram on bits 16..23 for elements in bin b0
        hist1 = tl.zeros((256,), dtype=tl.int32)
        for start in range(0, live, BLOCK):
            c = start + offs
            m = c < live
            val = tl.load(base + c, m, other=-float("inf"))
            u = val.to(tl.uint32, bitcast=True)
            u = tl.where((u & 0x7FFFFFFF) == 0, 0, u)
            ord_u = tl.where((u & 0x80000000) != 0, ~u, u ^ 0x80000000)
            hi = ((ord_u >> 24) & 0xFF).to(tl.int32)
            mid = ((ord_u >> 16) & 0xFF).to(tl.int32)
            hist1 += tl.histogram(mid, 256, mask=m & (hi == b0))

        csum1 = tl.cumsum(hist1, axis=0)
        total1 = tl.sum(hist1, axis=0)
        gt1 = total1 - csum1
        ge1 = gt1 + hist1
        b1 = tl.max(tl.where(ge1 >= need_from_b0, bins, 0), axis=0)
        gt_b1 = tl.sum(tl.where(bins == b1, gt1, 0), axis=0)

        thresh16 = ((b0 << 8) | b1).to(tl.uint32)
        strict_cnt = gt_b0 + gt_b1

        # Pass 3: scatter selected region IDs into OutIdx[p, start_row + q, 0..511]
        out_base = OutIdx + (p * total_rows + (start_row + q)) * 512
        pos_gt = 0
        pos_eq = strict_cnt
        for start in range(0, live, BLOCK):
            c = start + offs
            m = c < live
            val = tl.load(base + c, m, other=-float("inf"))
            u = val.to(tl.uint32, bitcast=True)
            u = tl.where((u & 0x7FFFFFFF) == 0, 0, u)
            ord_u = tl.where((u & 0x80000000) != 0, ~u, u ^ 0x80000000)
            top16 = ord_u >> 16

            is_gt = m & (top16 > thresh16)
            gt_i = is_gt.to(tl.int32)
            gt_off = pos_gt + tl.cumsum(gt_i, axis=0) - 1
            tl.store(out_base + gt_off, c.to(tl.int32), mask=is_gt & (gt_off < 512))
            pos_gt += tl.sum(gt_i, axis=0)

            is_eq = m & (top16 == thresh16)
            eq_i = is_eq.to(tl.int32)
            eq_off = pos_eq + tl.cumsum(eq_i, axis=0) - 1
            tl.store(out_base + eq_off, c.to(tl.int32), mask=is_eq & (eq_off < 512))
            pos_eq += tl.sum(eq_i, axis=0)


    def step5_select_regions_sm120(
        *,
        index_q: torch.Tensor,  # [T, P * 4, 256] bf16 or fp8
        index_weights: torch.Tensor,  # [T, P * 4] bf16 or fp32
        compressed_index_keys: torch.Tensor,  # [pages, 8, 1, 256] uint8
        req_to_token: torch.Tensor,
        request_slot_ptr: torch.Tensor,  # [B] tensor holding live request slots
        row_to_req: torch.Tensor,
        positions: torch.Tensor,
        score_width: int,
        scoring_weight_scale: float | None = None,
        batch_size: int = 1,
        is_decode_or_verify: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows, total_heads, head_dim = index_q.shape
        if total_heads not in (8, 16) or head_dim != 256:
            raise ValueError(
                f"step5_select_regions_sm120 expects 8 or 16 heads of dim 256, got {(total_heads, head_dim)}"
            )
        num_providers = total_heads // 4
        device = index_q.device
        packed = torch.empty((num_providers, rows, 513), dtype=torch.int64, device=device)
        counts = torch.empty((num_providers, rows), dtype=torch.int32, device=device)
        lengths = torch.empty((num_providers, rows), dtype=torch.int32, device=device)
        if rows == 0:
            return packed, counts, lengths

        positions_p = positions.unsqueeze(0).expand(num_providers, -1).reshape(-1).contiguous()
        row_to_req_p = row_to_req.unsqueeze(0).expand(num_providers, -1).reshape(-1).contiguous()
        ids_p = torch.empty((num_providers * rows, 513), dtype=torch.int32, device=device)

        if score_width <= 512:
            pack_regions(
                ids_p,
                positions_p,
                row_to_req_p,
                ids_p,
                counts.view(-1),
                selected_k=0,
                req_to_token=req_to_token,
                packed=packed.view(-1, 513),
                causal_lengths=lengths.view(-1),
            )
            return packed, counts, lengths

        q_fp8 = (
            index_q
            if index_q.dtype == torch.float8_e4m3fn and index_q.is_contiguous()
            else index_q.to(torch.float8_e4m3fn).contiguous()
        )
        w_f32 = (
            index_weights.float() * scoring_weight_scale
            if scoring_weight_scale is not None
            else index_weights.float()
        ).contiguous()

        topk_indices = torch.empty((num_providers, rows, 512), dtype=torch.int32, device=device)

        if is_decode_or_verify and batch_size >= 1 and rows % batch_size == 0 and (rows // batch_size) in (1, 4):
            width = rows // batch_size
            score_buf = torch.empty((num_providers, rows, score_width), dtype=torch.float32, device=device)
            _score_fp8_fused_decode_kernel[
                (batch_size, triton.cdiv(score_width, 64))
            ](
                q_fp8,
                w_f32,
                compressed_index_keys,
                req_to_token,
                positions,
                row_to_req,
                score_buf,
                rows,
                score_width,
                req_to_token.stride(0),
                width,
                num_providers,
                64,
                num_warps=4,
                num_stages=2,
            )
            _topk512_radix_kernel[(num_providers * rows,)](
                score_buf,
                positions,
                row_to_req,
                topk_indices,
                rows,
                rows,
                0,
                score_width,
                2048,
                num_warps=4,
            )
        elif batch_size == 1:
            # Single-request prefill: unswizzle compressed keys ONCE for all providers and tiles.
            k_contig = torch.empty((score_width, 256), dtype=torch.uint8, device=device)
            _unswizzle_ck_kernel[(triton.cdiv(score_width, 32),)](
                compressed_index_keys,
                req_to_token,
                request_slot_ptr,
                positions,
                k_contig,
                req_to_token.stride(0),
                score_width,
                rows,
                rows <= 32,
                32,
                num_warps=4,
            )
            max_elems = 256 * 1024 * 1024
            max_tile_t = max(16, (max_elems // (num_providers * score_width)) // 16 * 16)
            tile_t = min(rows, max_tile_t)
            score_buf = torch.empty((num_providers, tile_t, score_width), dtype=torch.float32, device=device)

            for start in range(0, rows, tile_t):
                end = min(start + tile_t, rows)
                cur_t = end - start
                cur_scores = (
                    score_buf[:, :cur_t, :]
                    if cur_t == tile_t
                    else torch.empty((num_providers, cur_t, score_width), dtype=torch.float32, device=device)
                )
                _score_fp8_all_providers_kernel[
                    (triton.cdiv(cur_t, 16), triton.cdiv(score_width, 128))
                ](
                    q_fp8[start:end],
                    w_f32[start:end],
                    k_contig,
                    positions[start:end],
                    row_to_req[start:end],
                    cur_scores,
                    cur_t,
                    score_width,
                    num_providers,
                    16,
                    128,
                    num_warps=8,
                    num_stages=2,
                )
                _topk512_radix_kernel[(num_providers * cur_t,)](
                    cur_scores,
                    positions[start:end],
                    row_to_req[start:end],
                    topk_indices,
                    cur_t,
                    rows,
                    start,
                    score_width,
                    2048,
                    num_warps=4,
                )
        else:
            # Multi-request extend: fused swizzled gather + FP8 scoring in 4-row tiles.
            max_elems = 256 * 1024 * 1024
            max_tile_t = max(16, (max_elems // (num_providers * score_width)) // 16 * 16)
            tile_t = min(rows, max_tile_t)
            score_buf = torch.empty((num_providers, tile_t, score_width), dtype=torch.float32, device=device)

            for start in range(0, rows, tile_t):
                end = min(start + tile_t, rows)
                cur_t = end - start
                cur_scores = (
                    score_buf[:, :cur_t, :]
                    if cur_t == tile_t
                    else torch.empty((num_providers, cur_t, score_width), dtype=torch.float32, device=device)
                )
                _score_fp8_fused_multireq_kernel[
                    (triton.cdiv(cur_t, 4), triton.cdiv(score_width, 64))
                ](
                    q_fp8[start:end],
                    w_f32[start:end],
                    compressed_index_keys,
                    req_to_token,
                    positions[start:end],
                    row_to_req[start:end],
                    cur_scores,
                    cur_t,
                    score_width,
                    req_to_token.stride(0),
                    num_providers,
                    64,
                    num_warps=4,
                    num_stages=2,
                )
                _topk512_radix_kernel[(num_providers * cur_t,)](
                    cur_scores,
                    positions[start:end],
                    row_to_req[start:end],
                    topk_indices,
                    cur_t,
                    rows,
                    start,
                    score_width,
                    2048,
                    num_warps=4,
                )

        pack_regions(
            topk_indices.view(num_providers * rows, 512),
            positions_p,
            row_to_req_p,
            ids_p,
            counts.view(-1),
            selected_k=512,
            req_to_token=req_to_token,
            packed=packed.view(-1, 513),
            causal_lengths=lengths.view(-1),
        )
        return packed, counts, lengths


    def step5_select_regions_sm120_4prov(
        *,
        index_q: torch.Tensor,
        index_weights: torch.Tensor,
        compressed_index_keys: torch.Tensor,
        req_to_token: torch.Tensor,
        request_slot_ptr: torch.Tensor,
        row_to_req: torch.Tensor,
        positions: torch.Tensor,
        score_width: int,
        scoring_weight_scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Backwards-compatible entry point."""
        return step5_select_regions_sm120(
            index_q=index_q,
            index_weights=index_weights,
            compressed_index_keys=compressed_index_keys,
            req_to_token=req_to_token,
            request_slot_ptr=request_slot_ptr,
            row_to_req=row_to_req,
            positions=positions,
            score_width=score_width,
            scoring_weight_scale=scoring_weight_scale,
            batch_size=1,
            is_decode_or_verify=False,
        )
