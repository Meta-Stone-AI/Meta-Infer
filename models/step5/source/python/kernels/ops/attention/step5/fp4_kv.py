# SPDX-License-Identifier: Apache-2.0
"""Step5 FULL KV in slot-major NVFP4 with linear E4M3 block scales."""

from os import getenv as _step5_getenv
_step5_role = _step5_getenv("METAINFER_ROLE")
if _step5_role not in ("prefill", "decode"):
    raise RuntimeError("Step5 requires METAINFER_ROLE=prefill or METAINFER_ROLE=decode")

if _step5_role == "prefill":

    import os

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4.fp4_indexer import _fp4_e2m1_code_rne

if _step5_role == "prefill":

    STEP5_FP4_PREFILL_FP8_TOKEN_LIMIT = 1048576
    _STEP5_SM120_VALUE_PAIR_UNPACK = os.environ.get("METAINFER_STEP5_ENABLE_SM120_PREFILL_VALUE_UNPACK", "0") == "1"
else:

    STEP5_FP4_PREFILL_FP8_TOKEN_LIMIT = 262144


@triton.jit
def _store(
    k,
    v,
    loc,
    k_out,
    v_out,
    ks,
    vs,
    groups: tl.constexpr,
    total_groups,
    loc_stride: tl.constexpr,
    data_stride: tl.constexpr,
    scale_stride: tl.constexpr,
    PACK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    pair = tl.arange(0, 8)
    mask = group < total_groups
    if tl.program_id(1) == 0:
        src, dst, scales = k, k_out, ks
    else:
        src, dst, scales = v, v_out, vs
    x = group[:, None] * 16 + pair[None, :] * 2
    lo = tl.load(src + x, mask[:, None], 0).to(tl.float32)
    hi = tl.load(src + x + 1, mask[:, None], 0).to(tl.float32)
    amax = tl.max(tl.maximum(tl.abs(lo), tl.abs(hi)), 1)
    scale = tl.clamp(amax / 6.0, 2.0**-9, 448.0).to(tl.float8e4nv)
    rounded_scale = scale.to(tl.float32)
    lo_bits = _fp4_e2m1_code_rne(lo / rounded_scale[:, None])
    hi_bits = _fp4_e2m1_code_rne(hi / rounded_scale[:, None])
    slot = group // groups
    if not PACK:
        slot = tl.load(loc + slot * loc_stride, mask, 0).to(tl.int64)
    dst_group = group % groups
    tl.store(
        dst + (slot * data_stride + dst_group * 8)[:, None] + pair[None, :],
        lo_bits | (hi_bits << 4),
        mask[:, None],
    )
    tl.store(
        scales + slot * scale_stride + dst_group, scale.to(tl.uint8, bitcast=True), mask
    )


def step5_nvfp4_kv_store(k, v, loc, k_out, v_out, ks, vs):
    rows, heads, dim = k.shape
    if rows:
        groups = heads * (dim // 16)
        total = rows * groups
        _store[(triton.cdiv(total, 32), 2)](
            k.contiguous(),
            v.contiguous(),
            loc,
            k_out,
            v_out,
            ks,
            vs,
            groups,
            total,
            loc.stride(0),
            k_out.stride(0),
            ks.stride(0),
            False,
            32,
        )


def _packed_kv_views(wire, heads, dim):
    data = heads * (dim // 2)
    scales = heads * (dim // 16)
    k, v, ks, vs = wire.split((data, data, scales, scales), dim=1)
    return (
        k.view(-1, heads, dim // 2),
        v.view(-1, heads, dim // 2),
        ks.view(-1, heads, dim // 16),
        vs.view(-1, heads, dim // 16),
    )


def step5_nvfp4_kv_pack(k, v):
    """Quantize rank-local K/V into a row-major uint8 collective payload."""
    rows, heads, dim = k.shape
    groups = heads * (dim // 16)
    wire = torch.empty((rows, groups * 18), dtype=torch.uint8, device=k.device)
    if rows:
        k_out, v_out, ks, vs = _packed_kv_views(wire, heads, dim)
        total = rows * groups
        _store[(triton.cdiv(total, 32), 2)](
            k.contiguous(),
            v.contiguous(),
            None,
            k_out,
            v_out,
            ks,
            vs,
            groups,
            total,
            0,
            wire.stride(0),
            wire.stride(0),
            True,
            32,
        )
    return wire


def step5_nvfp4_kv_scatter(wire, loc, k, v, ks, vs):
    """Copy gathered NVFP4 payload and scales into the existing FULL KV slots."""
    _, heads, packed_dim = k.shape
    for dst, src in zip((k, v, ks, vs), _packed_kv_views(wire, heads, packed_dim * 2)):
        dst.index_copy_(0, loc, src)


@triton.jit
def load_nvfp4_kv(data, scales, head_row, channels, valid, dim: tl.constexpr):
    packed = tl.load(
        data + head_row[:, None] * (dim // 2) + channels[None, :] // 2,
        valid[:, None],
        0,
    )
    code = (packed >> ((channels[None, :] & 1) * 4)) & 15
    mag = code & 7
    value = tl.where(
        mag < 5,
        mag.to(tl.float32) * 0.5,
        tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)),
    )
    scale = tl.load(
        scales + head_row[:, None] * (dim // 16) + channels[None, :] // 16,
        valid[:, None],
        0,
    ).to(tl.float8e4nv, bitcast=True)
    return (tl.where(code & 8 != 0, -value, value) * scale.to(tl.float32)).to(
        tl.bfloat16
    )

if _step5_role == "prefill":


    @triton.jit
    def _load_nvfp4_pairs_for_fp8(data, scales, head_row, valid, dim: tl.constexpr):
        pair = tl.arange(0, 128)
        active = valid[:, None] & (pair[None, :] < dim // 2)
        packed = tl.load(data + head_row[:, None] * (dim // 2) + pair[None, :], active, 0)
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
        scale = tl.load(
            scales + head_row[:, None] * (dim // 16) + pair[None, :] // 8,
            active,
            0,
        ).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        # E2M1 times finite E4M3 fits in FP16. Keep the reference's BF16 rounding.
        values = tl.join(low * scale, high * scale)
        return tl.reshape(values, (head_row.shape[0], 256)).to(tl.bfloat16).to(tl.float32)


    @triton.jit
    def _prefill_fp8_pages(
        pages,
        k,
        v,
        ks,
        vs,
        k_out,
        v_out,
        ks_out,
        vs_out,
        rows,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        VALUES_ONLY: tl.constexpr = False,
        PAIR_UNPACK: tl.constexpr = False,
    ):
        head_row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        token = head_row // HEADS
        valid = head_row < rows
        page = tl.load(pages + token // 64, valid, 0)
        source = (page * 64 + token % 64) * HEADS + head_row % HEADS
        channels = tl.arange(0, 256)
        if not VALUES_ONLY and tl.program_id(1) == 0:
            data, scales, dst, dst_scale = k, ks, k_out, ks_out
        else:
            data, scales, dst, dst_scale = v, vs, v_out, vs_out
        if PAIR_UNPACK:
            values = _load_nvfp4_pairs_for_fp8(data, scales, source, valid, DIM)
        else:
            values = load_nvfp4_kv(
                data, scales, source, tl.where(channels < DIM, channels, 0), valid, DIM
            ).to(tl.float32)
            values = tl.where(channels[None, :] < DIM, values, 0.0)
        scale = tl.maximum(tl.max(tl.abs(values), axis=1), 1e-12) / 448.0
        tl.store(
            dst + head_row[:, None] * DIM + channels[None, :],
            (values / scale[:, None]).to(tl.float8e4nv),
            valid[:, None] & (channels[None, :] < DIM),
        )
        tl.store(dst_scale + head_row, scale, valid)
else:


    @triton.jit
    def _prefill_fp8_pages(
        pages,
        k,
        v,
        ks,
        vs,
        k_out,
        v_out,
        ks_out,
        vs_out,
        rows,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
    ):
        head_row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        token = head_row // HEADS
        valid = head_row < rows
        page = tl.load(pages + token // 64, valid, 0)
        source = (page * 64 + token % 64) * HEADS + head_row % HEADS
        channels = tl.arange(0, 256)
        if tl.program_id(1) == 0:
            data, scales, dst, dst_scale = k, ks, k_out, ks_out
        else:
            data, scales, dst, dst_scale = v, vs, v_out, vs_out
        values = load_nvfp4_kv(
            data, scales, source, tl.where(channels < DIM, channels, 0), valid, DIM
        ).to(tl.float32)
        values = tl.where(channels[None, :] < DIM, values, 0.0)
        scale = tl.maximum(tl.max(tl.abs(values), axis=1), 1e-12) / 448.0
        tl.store(
            dst + head_row[:, None] * DIM + channels[None, :],
            (values / scale[:, None]).to(tl.float8e4nv),
            valid[:, None] & (channels[None, :] < DIM),
        )
        tl.store(dst_scale + head_row, scale, valid)


def step5_nvfp4_prefill_fp8_pages(pages, k, v, ks, vs, k_out, v_out, ks_out, vs_out):
    heads = k_out.shape[1]
    rows = pages.numel() * 64 * heads
    if rows:
        _prefill_fp8_pages[(triton.cdiv(rows, 8), 2)](
            pages,
            k,
            v,
            ks,
            vs,
            k_out,
            v_out,
            ks_out,
            vs_out,
            rows,
            heads,
            k_out.shape[-1],
            8,
            num_warps=4,
        )

if _step5_role == "prefill":


    def step5_nvfp4_prefill_fp8_values(pages, v, vs, v_out, vs_out):
        heads = v_out.shape[1]
        dim = v_out.shape[-1]
        rows = pages.numel() * 64 * heads
        if rows:
            pair_unpack = _STEP5_SM120_VALUE_PAIR_UNPACK and dim == 192
            block_rows = 32 if pair_unpack else 8
            _prefill_fp8_pages[(triton.cdiv(rows, block_rows), 1)](
                pages, v, v, vs, vs, v_out, v_out, vs_out, vs_out,
                rows, heads, dim, block_rows, VALUES_ONLY=True, PAIR_UNPACK=pair_unpack, num_warps=4,
            )
