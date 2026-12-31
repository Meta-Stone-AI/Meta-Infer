# SPDX-License-Identifier: Apache-2.0
"""Step5 packed-region attention with BF16, FP8 or NVFP4 KV on SM120."""

from os import getenv as _step5_getenv
_step5_role = _step5_getenv("METAINFER_ROLE")
if _step5_role not in ("prefill", "decode"):
    raise RuntimeError("Step5 requires METAINFER_ROLE=prefill or METAINFER_ROLE=decode")

if _step5_role == "prefill":

    import logging
    import os

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.step5.fp4_kv import load_nvfp4_kv

if _step5_role == "prefill":


    _FP4_PREFILL_LAYOUTS_LOGGED = set()
    _FP4_LONG_QK = os.environ.get("METAINFER_STEP5_ENABLE_SM120_PREFILL_FP4_LONG_QK", "0") == "1"
    _FP4_LONG_LAYOUTS_LOGGED = set()


    @triton.jit
    def _quantize_fp4_query(q, width: tl.constexpr):
        heads: tl.constexpr = q.shape[0]
        grouped = tl.reshape(q.to(tl.float32), (heads, width // 16, 16))
        amax = tl.max(tl.abs(grouped), 2)
        scales = tl.clamp(amax / 6.0, 2.0**-9, 448.0).to(tl.float8e4nv)
        scaled = grouped / scales.to(tl.float32)[:, :, None]
        lo, hi = tl.split(tl.reshape(scaled, (heads, width // 16, 8, 2)))
        packed = tl.inline_asm_elementwise(
            """{
            .reg .b8 code;
            cvt.rn.satfinite.e2m1x2.f32 code, $2, $1;
            cvt.u32.u8 $0, code;
        }""",
            constraints="=r,f,f",
            args=[lo, hi],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        return tl.reshape(packed.to(tl.uint8), (heads, width // 2)), scales


    @triton.jit
    def _load_fp4_key(
        data, scales, head_row, valid, dim: tl.constexpr, start: tl.constexpr, width: tl.constexpr
    ):
        pairs = start // 2 + tl.arange(0, width // 2)
        blocks = start // 16 + tl.arange(0, width // 16)
        packed = tl.load(
            data + head_row[:, None] * (dim // 2) + pairs[None, :], valid[:, None], 0
        )
        block_scales = tl.load(
            scales + head_row[:, None] * (dim // 16) + blocks[None, :], valid[:, None], 0
        ).to(tl.float8e4nv, bitcast=True)
        return packed, block_scales


    @triton.jit
    def _load_nvfp4_value_pairs(
        data, scales, head_row, valid, dim: tl.constexpr, start: tl.constexpr, width: tl.constexpr
    ):
        pairs = start // 2 + tl.arange(0, width // 2)
        packed = tl.load(
            data + head_row[:, None] * (dim // 2) + pairs[None, :], valid[:, None], 0
        )
        low, high = tl.inline_asm_elementwise(
            """{
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 converted;
            mov.b32 {b0, b1, b2, b3}, $2;
            cvt.rn.f16x2.e2m1x2 converted, b0;
            mov.b32 {$0, $1}, converted;
        }""",
            constraints="=h,=h,r",
            args=[packed.to(tl.uint32)],
            dtype=(tl.float16, tl.float16),
            is_pure=True,
            pack=1,
        )
        scale_bits = tl.load(
            scales + head_row[:, None] * (dim // 16) + pairs[None, :] // 8, valid[:, None], 0
        )
        scale = scale_bits.to(tl.float8e4nv, bitcast=True).to(tl.float16)
        return tl.reshape(tl.join(low * scale, high * scale), (head_row.shape[0], width)).to(tl.bfloat16)


    @triton.jit
    def _sparse_attention_bf16(
        q_ptr,
        k_ptr,
        v_ptr,
        ks_ptr,
        vs_ptr,
        packed_ptr,
        counts_ptr,
        lengths_ptr,
        out_ptr,
        lse_ptr,
        provider_packed_stride: tl.constexpr,
        provider_count_stride: tl.constexpr,
        provider_length_stride: tl.constexpr,
        packed_stride: tl.constexpr,
        region_capacity: tl.constexpr,
        kv_slots: tl.constexpr,
        kv_heads: tl.constexpr,
        heads: tl.constexpr,
        head_dim: tl.constexpr,
        scale_log2: tl.constexpr,
        block_heads: tl.constexpr,
        block_tokens: tl.constexpr,
        NVFP4: tl.constexpr,
        NATIVE_FP4_QK: tl.constexpr = False,
    ):
        row = tl.program_id(0).to(tl.int64)
        provider = tl.program_id(1)
        h = provider * block_heads + tl.arange(0, block_heads)
        d0 = tl.arange(0, 128)
        d1 = tl.arange(0, 64)
        t = tl.arange(0, block_tokens)
        q_base = (row * heads + h[:, None]) * head_dim
        h_mask = h[:, None] < heads
        q0 = tl.load(q_ptr + q_base + d0[None, :], h_mask, 0.0)
        q1 = tl.load(q_ptr + q_base + 128 + d1[None, :], h_mask, 0.0)
        if NATIVE_FP4_QK:
            q0_packed, q0_scale = _quantize_fp4_query(q0, 128)
            q1_packed, q1_scale = _quantize_fp4_query(q1, 64)
        count = tl.minimum(
            tl.load(counts_ptr + provider * provider_count_stride + row), region_capacity
        )
        causal_length = tl.load(lengths_ptr + provider * provider_length_stride + row)

        running_max = tl.full((block_heads,), -float("inf"), tl.float32)
        normalizer = tl.full((block_heads,), 0.0, tl.float32)
        acc0 = tl.full((block_heads, 128), 0.0, tl.float32)
        acc1 = tl.full((block_heads, 64), 0.0, tl.float32)

        for start in range(0, count * 8, block_tokens):
            token = start + t
            region = token // 8
            packed = tl.load(
                packed_ptr + provider * provider_packed_stride + row * packed_stride + region,
                region < count,
                0,
            )
            logical = (packed & 0xFFFFFFFF).to(tl.int64) + (token & 7)
            physical = (packed >> 32) * 8 + (token & 7)
            valid = (
                (region < count)
                & (logical < causal_length)
                & (physical >= 0)
                & (physical < kv_slots)
            )
            if NVFP4:
                head_row = physical * kv_heads + provider
                if NATIVE_FP4_QK:
                    k0_packed, k0_scale = _load_fp4_key(k_ptr, ks_ptr, head_row, valid, head_dim, 0, 128)
                    k1_packed, k1_scale = _load_fp4_key(k_ptr, ks_ptr, head_row, valid, head_dim, 128, 64)
                    v0 = _load_nvfp4_value_pairs(v_ptr, vs_ptr, head_row, valid, head_dim, 0, 128)
                    v1 = _load_nvfp4_value_pairs(v_ptr, vs_ptr, head_row, valid, head_dim, 128, 64)
                else:
                    k0 = load_nvfp4_kv(k_ptr, ks_ptr, head_row, d0, valid, head_dim)
                    k1 = load_nvfp4_kv(k_ptr, ks_ptr, head_row, 128 + d1, valid, head_dim)
                    v0 = load_nvfp4_kv(v_ptr, vs_ptr, head_row, d0, valid, head_dim)
                    v1 = load_nvfp4_kv(v_ptr, vs_ptr, head_row, 128 + d1, valid, head_dim)
            else:
                kv_base = (physical[:, None] * kv_heads + provider) * head_dim
                k0 = tl.load(k_ptr + kv_base + d0[None, :], valid[:, None], 0.0)
                k1 = tl.load(k_ptr + kv_base + 128 + d1[None, :], valid[:, None], 0.0)
                v0 = tl.load(v_ptr + kv_base + d0[None, :], valid[:, None], 0.0)
                v1 = tl.load(v_ptr + kv_base + 128 + d1[None, :], valid[:, None], 0.0)

            if NATIVE_FP4_QK:
                scores = tl.dot_scaled(q0_packed, q0_scale, "e2m1", tl.trans(k0_packed), k0_scale, "e2m1")
                scores = tl.dot_scaled(
                    q1_packed, q1_scale, "e2m1", tl.trans(k1_packed), k1_scale, "e2m1", scores
                )
            else:
                scores = tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))
            scores *= scale_log2
            scores = tl.where(valid[None, :], scores, -float("inf"))
            new_max = tl.maximum(running_max, tl.max(scores, axis=1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            decay = tl.math.exp2(running_max - safe_max)
            probs = tl.math.exp2(scores - safe_max[:, None])
            normalizer = decay * normalizer + tl.sum(probs, axis=1)
            p_bf16 = probs.to(tl.bfloat16)
            acc0 = tl.dot(p_bf16, v0, acc0 * decay[:, None])
            acc1 = tl.dot(p_bf16, v1, acc1 * decay[:, None])
            running_max = new_max

        nonempty = normalizer > 0.0
        inv_denom = tl.where(nonempty, 1.0 / normalizer, 0.0)
        tl.store(out_ptr + q_base + d0[None, :], (acc0 * inv_denom[:, None]).to(tl.bfloat16), h_mask)
        tl.store(out_ptr + q_base + 128 + d1[None, :], (acc1 * inv_denom[:, None]).to(tl.bfloat16), h_mask)
        lse = tl.where(
            nonempty,
            running_max * 0.6931471805599453 + tl.log(tl.where(nonempty, normalizer, 1.0)),
            -float("inf"),
        )
        tl.store(lse_ptr + row * heads + h, lse, h < heads)


    # Prefill scratch grows each chunk. Do not compile a new kernel for each
    # scratch size or layout of the packed sparse selections.
    @triton.jit(
        do_not_specialize=[
            "provider_packed_stride",
            "provider_count_stride",
            "provider_length_stride",
            "packed_stride",
            "region_capacity",
            "kv_slots",
            "raw_kv_slots",
        ]
    )
    def _sparse_attention_fp8kv(
        q_ptr,
        k_ptr,
        v_ptr,
        ks_ptr,
        vs_ptr,
        packed_ptr,
        counts_ptr,
        lengths_ptr,
        out_ptr,
        lse_ptr,
        provider_packed_stride,
        provider_count_stride,
        provider_length_stride,
        packed_stride,
        region_capacity,
        kv_slots,
        kv_heads: tl.constexpr,
        heads: tl.constexpr,
        head_dim: tl.constexpr,
        scale_log2: tl.constexpr,
        block_heads: tl.constexpr,
        block_tokens: tl.constexpr,
        raw_kv_slots,
        value_page_map,
        value_page_count,
        FP4_KEYS: tl.constexpr,
        STEP5_I32: tl.constexpr,
        STEP5_GROUPS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        provider = tl.program_id(1)
        h = provider * block_heads + tl.arange(0, block_heads)
        d0 = tl.arange(0, 128)
        d1 = tl.arange(0, 64)
        t = tl.arange(0, block_tokens)
        q_base = (row * heads + h[:, None]) * head_dim
        h_mask = h[:, None] < heads
        q0_f = tl.load(q_ptr + q_base + d0[None, :], h_mask, 0.0).to(tl.float32)
        q1_f = tl.load(q_ptr + q_base + 128 + d1[None, :], h_mask, 0.0).to(tl.float32)
        if FP4_KEYS:
            q0, qs0 = _quantize_fp4_query(q0_f, 128)
            q1, qs1 = _quantize_fp4_query(q1_f, 64)
        else:
            q_amax = tl.maximum(tl.max(tl.abs(q0_f), axis=1), tl.max(tl.abs(q1_f), axis=1))
            q_scale = tl.maximum(q_amax, 1e-12) / 448.0
            q0 = (q0_f / q_scale[:, None]).to(tl.float8e4nv)
            q1 = (q1_f / q_scale[:, None]).to(tl.float8e4nv)
            q_scale_log2 = q_scale * scale_log2

        count = tl.minimum(
            tl.load(counts_ptr + provider * provider_count_stride + row), region_capacity
        )
        causal_length = tl.load(lengths_ptr + provider * provider_length_stride + row)

        running_max = tl.full((block_heads,), -float("inf"), tl.float32)
        normalizer = tl.full((block_heads,), 0.0, tl.float32)
        acc0 = tl.full((block_heads, 128), 0.0, tl.float32)
        acc1 = tl.full((block_heads, 64), 0.0, tl.float32)

        for start in range(0, count * 8, block_tokens):
            token = start + t
            region = token // 8
            if STEP5_GROUPS:
                octet = start // 8 + tl.arange(0, block_tokens // 8)
                packed8 = tl.load(
                    packed_ptr + provider * provider_packed_stride + row * packed_stride + octet,
                    octet < count,
                    0,
                )
                packed = tl.reshape(tl.broadcast_to(packed8[:,None], (block_tokens // 8, 8)), (block_tokens,))
            else:
                packed = tl.load(
                    packed_ptr + provider * provider_packed_stride + row * packed_stride + region,
                    region < count,
                    0,
                )
            logical = (packed & 0xFFFFFFFF).to(tl.int64) + (token & 7)
            if STEP5_I32:
                region_id = (packed >> 32).to(tl.int32)
                raw_page = region_id >> 3
                live_page = (
                    (region < count)
                    & (region_id >= 0)
                    & (region_id < raw_kv_slots // 8)
                    & (raw_page < value_page_count)
                )
                mapped_page = tl.load(value_page_map + raw_page, live_page, -1)
                raw_physical = region_id * 8 + (token & 7)
                mapped_ok = (mapped_page >= 0) & (mapped_page < kv_slots // 64)
                physical = tl.where(mapped_ok, mapped_page.to(tl.int32) * 64 + (raw_physical & 63), -1)
            else:
                physical = (packed >> 32) * 8 + (token & 7)
                if FP4_KEYS:
                    raw_physical = physical
                    raw_page = raw_physical // 64
                    live_page = (
                        (region < count)
                        & (raw_physical >= 0)
                        & (raw_physical < raw_kv_slots)
                        & (raw_page < value_page_count)
                    )
                    mapped_page = tl.load(value_page_map + raw_page, live_page, -1)
                    physical = mapped_page.to(tl.int64) * 64 + (raw_physical & 63)
            valid = (
                (region < count)
                & (logical < causal_length)
                & (physical >= 0)
                & (physical < kv_slots)
            )
            if FP4_KEYS:
                # V uses the dense FP8 workspace. K keeps the original pool locations.
                valid = valid & live_page
                k_row = raw_physical * kv_heads + provider
                k0, ks0 = _load_fp4_key(k_ptr, ks_ptr, k_row, valid, head_dim, 0, 128)
                k1, ks1 = _load_fp4_key(k_ptr, ks_ptr, k_row, valid, head_dim, 128, 64)
                scores = tl.dot_scaled(q0, qs0, "e2m1", tl.trans(k0), ks0, "e2m1")
                scores = tl.dot_scaled(q1, qs1, "e2m1", tl.trans(k1), ks1, "e2m1", scores)
                scores *= scale_log2

            kv_slot_idx = physical * kv_heads + provider
            vs = tl.load(vs_ptr + kv_slot_idx, valid, 0.0)
            kv_base = kv_slot_idx[:, None] * head_dim
            v0 = tl.load(v_ptr + kv_base + d0[None, :], valid[:, None], 0.0)
            v1 = tl.load(v_ptr + kv_base + 128 + d1[None, :], valid[:, None], 0.0)

            if not FP4_KEYS:
                ks = tl.load(ks_ptr + kv_slot_idx, valid, 0.0)
                k0 = tl.load(k_ptr + kv_base + d0[None, :], valid[:, None], 0.0)
                k1 = tl.load(k_ptr + kv_base + 128 + d1[None, :], valid[:, None], 0.0)
                scores = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * (
                    q_scale_log2[:, None] * ks[None, :]
                )
            scores = tl.where(valid[None, :], scores, -float("inf"))
            new_max = tl.maximum(running_max, tl.max(scores, axis=1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            decay = tl.math.exp2(running_max - safe_max)
            probs = tl.math.exp2(scores - safe_max[:, None])
            normalizer = decay * normalizer + tl.sum(probs, axis=1)
            pv = probs * vs[None, :]
            pv_amax = tl.max(pv, axis=1)
            pv_scale = tl.maximum(pv_amax, 1e-12) / 448.0
            pv_fp8 = (pv / pv_scale[:, None]).to(tl.float8e4nv)
            acc0 = acc0 * decay[:, None] + tl.dot(pv_fp8, v0) * pv_scale[:, None]
            acc1 = acc1 * decay[:, None] + tl.dot(pv_fp8, v1) * pv_scale[:, None]
            running_max = new_max

        nonempty = normalizer > 0.0
        inv_denom = tl.where(nonempty, 1.0 / normalizer, 0.0)
        tl.store(out_ptr + q_base + d0[None, :], (acc0 * inv_denom[:, None]).to(tl.bfloat16), h_mask)
        tl.store(out_ptr + q_base + 128 + d1[None, :], (acc1 * inv_denom[:, None]).to(tl.bfloat16), h_mask)
        lse = tl.where(
            nonempty,
            running_max * 0.6931471805599453 + tl.log(tl.where(nonempty, normalizer, 1.0)),
            -float("inf"),
        )
        tl.store(lse_ptr + row * heads + h, lse, h < heads)


    def step5_sparse_attention_sm120(
        q, k, v, packed, counts, lengths, out, lse, scale, *, k_scale=None, v_scale=None,
        value_page_map=None,
    ):
        """Write attention output and natural-log LSE for packed causal regions."""
        rows, heads, head_dim = q.shape
        if head_dim != 192 or heads not in (8, 16, 32, 48, 64):
            raise ValueError("Step5 SM120 expects 8-64 query heads in steps of 8")
        if q.dtype != torch.bfloat16:
            raise ValueError("Step5 SM120 sparse attention requires BF16 Q")
        if packed.ndim == 2:
            provider_packed_stride = provider_count_stride = provider_length_stride = 0
            packed_stride = packed.stride(0)
            region_capacity = packed.shape[1]
        elif packed.ndim == 3 and packed.shape[0] * 16 == heads:
            provider_packed_stride = packed.stride(0)
            provider_count_stride = counts.stride(0)
            provider_length_stride = lengths.stride(0)
            packed_stride = packed.stride(1)
            region_capacity = packed.shape[2]
        else:
            raise ValueError("Step5 packed selections must be per-row or per-provider")
        if rows == 0:
            return

        scale_log2 = scale * 1.4426950408889634
        grid = (rows, triton.cdiv(heads, 16))
        fp4_keys = value_page_map is not None
        if fp4_keys or (k.dtype == torch.float8_e4m3fn and v.dtype == torch.float8_e4m3fn):
            if k_scale is None or v_scale is None:
                raise ValueError("Step5 SM120 FP8 KV requires k_scale and v_scale")
            if fp4_keys:
                if (
                    value_page_map.ndim != 1
                    or value_page_map.dtype not in (torch.int32, torch.int64)
                    or not value_page_map.is_contiguous()
                    or value_page_map.device != packed.device
                ):
                    raise ValueError("Step5 FP4 prefill requires a contiguous value page map")
                if (
                    packed.dtype != torch.int64
                    or k.dtype != torch.uint8 or k.shape[-1] != head_dim // 2
                    or k_scale.dtype != torch.uint8
                    or k_scale.shape != (*k.shape[:-1], head_dim // 16)
                    or v.dtype != torch.float8_e4m3fn or v.shape[1] != k.shape[1]
                    or v_scale.dtype != torch.float32 or v_scale.shape != v.shape[:-1]
                ):
                    raise ValueError("Step5 hybrid prefill requires packed K, FP8 V, and a value page map")
            step5_tune = (
                fp4_keys and heads == 64 and rows >= 256 and packed.ndim == 3
                and k.shape[0] % 8 == 0 and v.shape[0] % 64 == 0
                and k.numel() < 2**31 and v.numel() < 2**31
            )
            _sparse_attention_fp8kv[grid](
                q,
                k,
                v,
                k_scale,
                v_scale,
                packed,
                counts,
                lengths,
                out,
                lse,
                provider_packed_stride,
                provider_count_stride,
                provider_length_stride,
                packed_stride,
                region_capacity,
                v.shape[0],
                v.shape[1],
                heads,
                head_dim,
                scale_log2,
                16,
                64,
                k.shape[0],
                value_page_map if fp4_keys else packed,
                value_page_map.numel() if fp4_keys else 0,
                FP4_KEYS=fp4_keys,
                STEP5_I32=step5_tune and True,
                STEP5_GROUPS=step5_tune and True,
                num_warps=2,
                num_stages=3 if step5_tune and q.device.index<4 else 2,
            )
            layout = (heads, head_dim)
            if fp4_keys and layout not in _FP4_PREFILL_LAYOUTS_LOGGED:
                _FP4_PREFILL_LAYOUTS_LOGGED.add(layout)
                logging.getLogger(__name__).info(
                    "Step5 SM120 prefill FP4 QK and FP8 PV rows=%d heads=%d dim=%d",
                    rows, heads, head_dim,
                )
            return

        nvfp4 = k.dtype == v.dtype == torch.uint8
        if nvfp4:
            scale_shape = (*k.shape[:-1], head_dim // 16)
            if (
                k.shape != v.shape
                or k.shape[-1] != head_dim // 2
                or any(
                    s is None or s.shape != scale_shape or s.dtype != torch.uint8
                    for s in (k_scale, v_scale)
                )
            ):
                raise ValueError("Step5 NVFP4 requires packed K/V and linear E4M3 scales")
        elif k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
            raise ValueError("Step5 SM120 requires BF16, FP8 or NVFP4 K/V")
        long_fp4 = (
            _FP4_LONG_QK and nvfp4 and heads == 64 and k.shape[1] == 4
            and packed.ndim == 3 and torch.cuda.get_device_capability(q.device) == (12, 0)
        )
        _sparse_attention_bf16[grid](
            q,
            k,
            v,
            k_scale if nvfp4 else k,
            v_scale if nvfp4 else v,
            packed,
            counts,
            lengths,
            out,
            lse,
            provider_packed_stride,
            provider_count_stride,
            provider_length_stride,
            packed_stride,
            region_capacity,
            k.shape[0],
            k.shape[1],
            heads,
            head_dim,
            scale_log2,
            16,
            64 if long_fp4 else 32,
            nvfp4,
            NATIVE_FP4_QK=long_fp4,
            num_warps=2 if long_fp4 else 4,
            num_stages=2,
        )
        layout = (heads, head_dim)
        if long_fp4 and layout not in _FP4_LONG_LAYOUTS_LOGGED:
            _FP4_LONG_LAYOUTS_LOGGED.add(layout)
            logging.getLogger(__name__).info(
                "Step5 SM120 prefill FP4 QK and BF16 PV without scratch rows=%d heads=%d dim=%d",
                rows, heads, head_dim,
            )
else:


    @triton.jit
    def _load_nvfp4_pairs(
        data,
        scales,
        head_row,
        valid,
        dim: tl.constexpr,
        start: tl.constexpr,
        width: tl.constexpr,
    ):
        pair = start // 2 + tl.arange(0, width // 2)
        packed = tl.load(
            data + head_row[:, None] * (dim // 2) + pair[None, :], valid[:, None], 0
        )
        low, high = tl.inline_asm_elementwise(
            """{
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 converted;
            mov.b32 {b0, b1, b2, b3}, $2;
            cvt.rn.f16x2.e2m1x2 converted, b0;
            mov.b32 {$0, $1}, converted;
        }""",
            constraints="=h,=h,r",
            args=[packed.to(tl.uint32)],
            dtype=(tl.float16, tl.float16),
            is_pure=True,
            pack=1,
        )
        scale_bits = tl.load(
            scales + head_row[:, None] * (dim // 16) + pair[None, :] // 8,
            valid[:, None],
            0,
        )
        scale = scale_bits.to(tl.float8e4nv, bitcast=True).to(tl.float16)
        # Finite E2M1 times E4M3 is representable in FP16 before the BF16 rounding.
        joined = tl.join(low * scale, high * scale)
        return tl.reshape(joined, (head_row.shape[0], width)).to(tl.bfloat16)


    @triton.jit
    def _sparse_attention_bf16(
        q_ptr,
        k_ptr,
        v_ptr,
        ks_ptr,
        vs_ptr,
        packed_ptr,
        counts_ptr,
        lengths_ptr,
        out_ptr,
        lse_ptr,
        provider_packed_stride: tl.constexpr,
        provider_count_stride: tl.constexpr,
        provider_length_stride: tl.constexpr,
        packed_stride: tl.constexpr,
        region_capacity: tl.constexpr,
        kv_slots: tl.constexpr,
        kv_heads: tl.constexpr,
        heads: tl.constexpr,
        head_dim: tl.constexpr,
        scale_log2: tl.constexpr,
        block_heads: tl.constexpr,
        block_tokens: tl.constexpr,
        NVFP4: tl.constexpr,
        PARTS: tl.constexpr,
        PAIR_UNPACK: tl.constexpr = False,
        REORDER: tl.constexpr = 0,
    ):
        row = tl.program_id(0).to(tl.int64)
        if REORDER:
            if REORDER==1:
                row = (row // (PARTS*4))*4+row%4
            else:
                row = row//PARTS
        provider = tl.program_id(1)
        h = provider * block_heads + tl.arange(0, block_heads)
        d0 = tl.arange(0, 128)
        d1 = tl.arange(0, 64)
        t = tl.arange(0, block_tokens)
        q_base = (row * heads + h[:, None]) * head_dim
        h_mask = h[:, None] < heads
        q0 = tl.load(q_ptr + q_base + d0[None, :], h_mask, 0.0)
        q1 = tl.load(q_ptr + q_base + 128 + d1[None, :], h_mask, 0.0)
        count = tl.minimum(
            tl.load(counts_ptr + provider * provider_count_stride + row), region_capacity
        )
        causal_length = tl.load(lengths_ptr + provider * provider_length_stride + row)
        first = 0
        last = count * 8
        if PARTS > 1:
            part = tl.program_id(2)
            if REORDER==1:
                part = (tl.program_id(0)//4)%PARTS
            elif REORDER==2:
                part = tl.program_id(0)%PARTS
            span = tl.cdiv(last, PARTS * block_tokens) * block_tokens
            first = part * span
            last = tl.minimum(last, first + span)

        running_max = tl.full((block_heads,), -float("inf"), tl.float32)
        normalizer = tl.full((block_heads,), 0.0, tl.float32)
        acc0 = tl.full((block_heads, 128), 0.0, tl.float32)
        acc1 = tl.full((block_heads, 64), 0.0, tl.float32)

        for start in range(first, last, block_tokens):
            token = start + t
            region = token // 8
            packed = tl.load(
                packed_ptr + provider * provider_packed_stride + row * packed_stride + region,
                region < count,
                0,
            )
            logical = (packed & 0xFFFFFFFF).to(tl.int64) + (token & 7)
            physical = (packed >> 32) * 8 + (token & 7)
            valid = (
                (region < count)
                & (logical < causal_length)
                & (physical >= 0)
                & (physical < kv_slots)
            )
            if NVFP4:
                head_row = physical * kv_heads + provider
                if PAIR_UNPACK:
                    k0 = _load_nvfp4_pairs(k_ptr, ks_ptr, head_row, valid, head_dim, 0, 128)
                    k1 = _load_nvfp4_pairs(k_ptr, ks_ptr, head_row, valid, head_dim, 128, 64)
                    v0 = _load_nvfp4_pairs(v_ptr, vs_ptr, head_row, valid, head_dim, 0, 128)
                    v1 = _load_nvfp4_pairs(v_ptr, vs_ptr, head_row, valid, head_dim, 128, 64)
                else:
                    k0 = load_nvfp4_kv(k_ptr, ks_ptr, head_row, d0, valid, head_dim)
                    k1 = load_nvfp4_kv(k_ptr, ks_ptr, head_row, 128 + d1, valid, head_dim)
                    v0 = load_nvfp4_kv(v_ptr, vs_ptr, head_row, d0, valid, head_dim)
                    v1 = load_nvfp4_kv(v_ptr, vs_ptr, head_row, 128 + d1, valid, head_dim)
            else:
                kv_base = (physical[:, None] * kv_heads + provider) * head_dim
                k0 = tl.load(k_ptr + kv_base + d0[None, :], valid[:, None], 0.0)
                k1 = tl.load(k_ptr + kv_base + 128 + d1[None, :], valid[:, None], 0.0)
                v0 = tl.load(v_ptr + kv_base + d0[None, :], valid[:, None], 0.0)
                v1 = tl.load(v_ptr + kv_base + 128 + d1[None, :], valid[:, None], 0.0)

            scores = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * scale_log2
            scores = tl.where(valid[None, :], scores, -float("inf"))
            new_max = tl.maximum(running_max, tl.max(scores, axis=1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            decay = tl.math.exp2(running_max - safe_max)
            probs = tl.math.exp2(scores - safe_max[:, None])
            normalizer = decay * normalizer + tl.sum(probs, axis=1)
            p_bf16 = probs.to(tl.bfloat16)
            acc0 = tl.dot(p_bf16, v0, acc0 * decay[:, None])
            acc1 = tl.dot(p_bf16, v1, acc1 * decay[:, None])
            running_max = new_max

        nonempty = normalizer > 0.0
        inv_denom = tl.where(nonempty, 1.0 / normalizer, 0.0)
        state = row * heads + h
        if PARTS > 1:
            state = state * PARTS + part
        out_base = state[:, None] * head_dim
        tl.store(out_ptr + out_base + d0[None, :], acc0 * inv_denom[:, None], h_mask)
        tl.store(out_ptr + out_base + 128 + d1[None, :], acc1 * inv_denom[:, None], h_mask)
        lse = tl.where(
            nonempty,
            running_max * 0.6931471805599453 + tl.log(tl.where(nonempty, normalizer, 1.0)),
            -float("inf"),
        )
        tl.store(lse_ptr + state, lse, h < heads)


    @triton.jit
    def _merge_sparse_attention(
        partial, partial_lse, out, lse,
        PARTS: tl.constexpr, DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        state = tl.program_id(0).to(tl.int64)
        part = tl.arange(0, PARTS)
        dim = tl.arange(0, BLOCK_D)
        part_state = state * PARTS + part
        log_weight = tl.load(partial_lse + part_state)
        largest = tl.max(log_weight, 0)
        safe_max = tl.where(largest == -float("inf"), 0.0, largest)
        weight = tl.exp(log_weight - safe_max)
        total = tl.sum(weight, 0)
        values = tl.load(
            partial + part_state[:, None] * DIM + dim[None, :], dim[None, :] < DIM, 0.0
        )
        inv_total = tl.where(total > 0.0, 1.0 / total, 0.0)
        result = tl.sum(values * weight[:, None], 0) * inv_total
        tl.store(out + state * DIM + dim, result, dim < DIM)
        tl.store(lse + state, tl.where(total > 0.0, safe_max + tl.log(total), -float("inf")))


    # Prefill scratch grows each chunk. Do not compile a new kernel for each
    # scratch size or layout of the packed sparse selections.
    @triton.jit(
        do_not_specialize=[
            "provider_packed_stride",
            "provider_count_stride",
            "provider_length_stride",
            "packed_stride",
            "region_capacity",
            "kv_slots",
        ]
    )
    def _sparse_attention_fp8kv(
        q_ptr,
        k_ptr,
        v_ptr,
        ks_ptr,
        vs_ptr,
        packed_ptr,
        counts_ptr,
        lengths_ptr,
        out_ptr,
        lse_ptr,
        provider_packed_stride,
        provider_count_stride,
        provider_length_stride,
        packed_stride,
        region_capacity,
        kv_slots,
        kv_heads: tl.constexpr,
        heads: tl.constexpr,
        head_dim: tl.constexpr,
        scale_log2: tl.constexpr,
        block_heads: tl.constexpr,
        block_tokens: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        provider = tl.program_id(1)
        h = provider * block_heads + tl.arange(0, block_heads)
        d0 = tl.arange(0, 128)
        d1 = tl.arange(0, 64)
        t = tl.arange(0, block_tokens)
        q_base = (row * heads + h[:, None]) * head_dim
        h_mask = h[:, None] < heads
        q0_f = tl.load(q_ptr + q_base + d0[None, :], h_mask, 0.0).to(tl.float32)
        q1_f = tl.load(q_ptr + q_base + 128 + d1[None, :], h_mask, 0.0).to(tl.float32)
        q_amax = tl.maximum(tl.max(tl.abs(q0_f), axis=1), tl.max(tl.abs(q1_f), axis=1))
        q_scale = tl.maximum(q_amax, 1e-12) / 448.0
        q0 = (q0_f / q_scale[:, None]).to(tl.float8e4nv)
        q1 = (q1_f / q_scale[:, None]).to(tl.float8e4nv)
        q_scale_log2 = q_scale * scale_log2

        count = tl.minimum(
            tl.load(counts_ptr + provider * provider_count_stride + row), region_capacity
        )
        causal_length = tl.load(lengths_ptr + provider * provider_length_stride + row)

        running_max = tl.full((block_heads,), -float("inf"), tl.float32)
        normalizer = tl.full((block_heads,), 0.0, tl.float32)
        acc0 = tl.full((block_heads, 128), 0.0, tl.float32)
        acc1 = tl.full((block_heads, 64), 0.0, tl.float32)

        for start in range(0, count * 8, block_tokens):
            token = start + t
            region = token // 8
            packed = tl.load(
                packed_ptr + provider * provider_packed_stride + row * packed_stride + region,
                region < count,
                0,
            )
            logical = (packed & 0xFFFFFFFF).to(tl.int64) + (token & 7)
            physical = (packed >> 32) * 8 + (token & 7)
            valid = (
                (region < count)
                & (logical < causal_length)
                & (physical >= 0)
                & (physical < kv_slots)
            )
            kv_slot_idx = physical * kv_heads + provider
            ks = tl.load(ks_ptr + kv_slot_idx, valid, 0.0)
            vs = tl.load(vs_ptr + kv_slot_idx, valid, 0.0)
            kv_base = kv_slot_idx[:, None] * head_dim
            k0 = tl.load(k_ptr + kv_base + d0[None, :], valid[:, None], 0.0)
            k1 = tl.load(k_ptr + kv_base + 128 + d1[None, :], valid[:, None], 0.0)
            v0 = tl.load(v_ptr + kv_base + d0[None, :], valid[:, None], 0.0)
            v1 = tl.load(v_ptr + kv_base + 128 + d1[None, :], valid[:, None], 0.0)

            scores = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * (
                q_scale_log2[:, None] * ks[None, :]
            )
            scores = tl.where(valid[None, :], scores, -float("inf"))
            new_max = tl.maximum(running_max, tl.max(scores, axis=1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            decay = tl.math.exp2(running_max - safe_max)
            probs = tl.math.exp2(scores - safe_max[:, None])
            normalizer = decay * normalizer + tl.sum(probs, axis=1)
            pv = probs * vs[None, :]
            pv_amax = tl.max(pv, axis=1)
            pv_scale = tl.maximum(pv_amax, 1e-12) / 448.0
            pv_fp8 = (pv / pv_scale[:, None]).to(tl.float8e4nv)
            acc0 = acc0 * decay[:, None] + tl.dot(pv_fp8, v0) * pv_scale[:, None]
            acc1 = acc1 * decay[:, None] + tl.dot(pv_fp8, v1) * pv_scale[:, None]
            running_max = new_max

        nonempty = normalizer > 0.0
        inv_denom = tl.where(nonempty, 1.0 / normalizer, 0.0)
        tl.store(out_ptr + q_base + d0[None, :], (acc0 * inv_denom[:, None]).to(tl.bfloat16), h_mask)
        tl.store(out_ptr + q_base + 128 + d1[None, :], (acc1 * inv_denom[:, None]).to(tl.bfloat16), h_mask)
        lse = tl.where(
            nonempty,
            running_max * 0.6931471805599453 + tl.log(tl.where(nonempty, normalizer, 1.0)),
            -float("inf"),
        )
        tl.store(lse_ptr + row * heads + h, lse, h < heads)


    _STEP5_VERIFY_LAYOUT_BY_ROWS = {4: -1, 16: -1, 32: -1, 36: -1}
    _STEP5_VERIFY_LAYOUT_SEEN = set()


    def step5_sparse_attention_sm120(
        q, k, v, packed, counts, lengths, out, lse, scale, *,
        k_scale=None, v_scale=None, nvfp4_split_kv=False,
    ):
        """Write attention output and natural-log LSE for packed causal regions."""
        rows, heads, head_dim = q.shape
        if head_dim != 192 or heads not in (8, 16, 32, 48, 64):
            raise ValueError("Step5 SM120 expects 8-64 query heads in steps of 8")
        if q.dtype != torch.bfloat16:
            raise ValueError("Step5 SM120 sparse attention requires BF16 Q")
        if packed.ndim == 2:
            provider_packed_stride = provider_count_stride = provider_length_stride = 0
            packed_stride = packed.stride(0)
            region_capacity = packed.shape[1]
        elif packed.ndim == 3 and packed.shape[0] * 16 == heads:
            provider_packed_stride = packed.stride(0)
            provider_count_stride = counts.stride(0)
            provider_length_stride = lengths.stride(0)
            packed_stride = packed.stride(1)
            region_capacity = packed.shape[2]
        else:
            raise ValueError("Step5 packed selections must be per-row or per-provider")
        if rows == 0:
            return

        scale_log2 = scale * 1.4426950408889634
        grid = (rows, triton.cdiv(heads, 16))
        if k.dtype == torch.float8_e4m3fn and v.dtype == torch.float8_e4m3fn:
            if k_scale is None or v_scale is None:
                raise ValueError("Step5 SM120 FP8 KV requires k_scale and v_scale")
            _sparse_attention_fp8kv[grid](
                q,
                k,
                v,
                k_scale,
                v_scale,
                packed,
                counts,
                lengths,
                out,
                lse,
                provider_packed_stride,
                provider_count_stride,
                provider_length_stride,
                packed_stride,
                region_capacity,
                k.shape[0],
                k.shape[1],
                heads,
                head_dim,
                scale_log2,
                16,
                64,
                num_warps=2,
                num_stages=2,
            )
            return

        nvfp4 = k.dtype == v.dtype == torch.uint8
        if nvfp4:
            scale_shape = (*k.shape[:-1], head_dim // 16)
            if (
                k.shape != v.shape
                or k.shape[-1] != head_dim // 2
                or any(
                    s is None or s.shape != scale_shape or s.dtype != torch.uint8
                    for s in (k_scale, v_scale)
                )
            ):
                raise ValueError("Step5 NVFP4 requires packed K/V and linear E4M3 scales")
        elif k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
            raise ValueError("Step5 SM120 requires BF16, FP8 or NVFP4 K/V")
        pair_unpack = (
            nvfp4
            and nvfp4_split_kv
            and heads == 8
            and rows <= 104
            and rows % 4 == 0
            and region_capacity == 513
            and packed.ndim == 2
            and k.shape[1] == 1
            and torch.cuda.get_device_capability(q.device) == (12, 0)
        )
        if (
            not pair_unpack
            and nvfp4 and nvfp4_split_kv and rows in _STEP5_VERIFY_LAYOUT_BY_ROWS and heads == 8
            and k.shape[1:] == (1,96) and k.shape[0]%8 == 0 and region_capacity == 513
            and packed.ndim == 2 and packed.dtype == torch.int64 and packed.stride(-1) == 1
            and counts.is_contiguous() and lengths.is_contiguous() and q.is_contiguous()
            and out.is_contiguous() and lse.is_contiguous()
        ):
            from .verify_region_tiles import staged_attention
            mode = _STEP5_VERIFY_LAYOUT_BY_ROWS[rows]
            if rows not in _STEP5_VERIFY_LAYOUT_SEEN:
                import logging
                logging.getLogger(__name__).info("Step5 batched NVFP4 verify regions rows=%d cap=%d layout=%d",rows,region_capacity,mode)
                _STEP5_VERIFY_LAYOUT_SEEN.add(rows)
            return staged_attention(q,k,v,k_scale,v_scale,packed,counts,lengths,out,lse,scale,mode)
        parts = 1
        partial, partial_lse = out, lse
        if nvfp4 and nvfp4_split_kv:
            # Small speculative batches expose few independent query CTAs.
            parts = 16 if rows <= 32 else 8
            partial = torch.empty((rows, heads, parts, head_dim), dtype=torch.float32, device=q.device)
            partial_lse = torch.empty((rows, heads, parts), dtype=torch.float32, device=q.device)
        use_small_decode_tile = parts > 1 and heads == 8
        policy={4: (0, 2, 2), 8: (0, 2, 2), 12: (0, 2, 2)}.get(rows,(0,2,1)) if pair_unpack else (0,2,1)
        order, warps, stages=policy
        launch=(rows*parts,1,1) if order else (*grid,parts)
        _sparse_attention_bf16[launch](
            q,
            k,
            v,
            k_scale if nvfp4 else k,
            v_scale if nvfp4 else v,
            packed,
            counts,
            lengths,
            partial,
            partial_lse,
            provider_packed_stride,
            provider_count_stride,
            provider_length_stride,
            packed_stride,
            region_capacity,
            k.shape[0],
            k.shape[1],
            heads,
            head_dim,
            scale_log2,
            16,
            64 if pair_unpack else 32,
            nvfp4,
            parts,
            PAIR_UNPACK=pair_unpack, REORDER=order,
            num_warps=warps if use_small_decode_tile else 4,
            num_stages=stages if use_small_decode_tile else 2,
        )
        if parts > 1:
            _merge_sparse_attention[(rows * heads,)](
                partial, partial_lse, out, lse, parts, head_dim, triton.next_power_of_2(head_dim),
                num_warps=4,
            )
