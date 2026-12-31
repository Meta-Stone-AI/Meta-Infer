"""HY4 MLA record: E2M1[512], E4M3[32], FP32 outer scale, padding, BF16 RoPE[64]."""

import torch
import triton
import triton.language as tl

ROW_BYTES = 432

@triton.jit
def _scatter_packed(source, loc, cache):
    row = tl.program_id(0)
    slot = tl.load(loc + row).to(tl.int64)
    if slot > 0:
        columns = tl.arange(0, 512)
        data = tl.load(source + row * 432 + columns, columns < 432, 0)
        tl.store(cache + slot * 432 + columns, data, columns < 432)


@triton.jit
def _write(latent, rope, loc, cache, latent_stride: tl.constexpr,
           rope_stride: tl.constexpr, world: tl.constexpr, rank: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(loc + row).to(tl.int64)
    if (slot > 0) & (slot % world == rank):
        dest = cache + (slot // world) * 432
        cols = tl.arange(0, 512)
        x = tl.reshape(tl.load(latent + row * latent_stride + cols).to(tl.float32), (32, 16))
        block_max = tl.max(tl.abs(x), axis=1)
        outer = tl.maximum(tl.max(block_max, axis=0) / (448.0 * 6.0), 1e-30)
        scales = tl.minimum(block_max / (6.0 * outer), 448.0).to(tl.float8e4nv)
        scale = scales.to(tl.float32) * outer
        mag = tl.abs(x) / tl.where(scale > 0, scale, 1.0)[:, None]
        # E2M1 round-to-nearest-even, saturated at 6.
        code = ((mag > .25).to(tl.uint8) + (mag >= .75).to(tl.uint8)
                + (mag > 1.25).to(tl.uint8) + (mag >= 1.75).to(tl.uint8)
                + (mag > 2.5).to(tl.uint8) + (mag >= 3.5).to(tl.uint8)
                + (mag > 5).to(tl.uint8))
        code |= (x < 0).to(tl.uint8) << 3
        lo, hi = tl.split(tl.reshape(code, (256, 2)))
        tl.store(dest + tl.arange(0, 256), lo | (hi << 4))
        tl.store(dest + 256 + tl.arange(0, 32), scales.to(tl.uint8, bitcast=True))
        pad = tl.arange(0, 4)
        tl.store((dest + 288).to(tl.pointer_type(tl.float32)) + pad, tl.where(pad == 0, outer, 0.0))
        rc = tl.arange(0, 64)
        tl.store((dest + 304).to(tl.pointer_type(tl.bfloat16)) + rc,
                 tl.load(rope + row * rope_stride + rc))


def store_rows(cache, loc, latent, rope, *, dcp_size, dcp_rank):
    n = loc.numel()
    if n == 0:
        return
    latent = latent.reshape(n, 512)
    rope = rope.reshape(n, 64)
    if (cache.shape[-1] != ROW_BYTES or cache.element_size() != 1 or not cache.is_contiguous()
            or not loc.is_contiguous() or loc.dtype not in (torch.int32, torch.int64)
            or not 0 <= dcp_rank < dcp_size or rope.dtype != torch.bfloat16
            or latent.stride(-1) != 1 or rope.stride(-1) != 1):
        raise ValueError("Unsupported HY4 NVFP4 cache write layout")
    _write[(n,)](latent, rope, loc, cache.view(torch.uint8), latent.stride(0),
                 rope.stride(0), dcp_size, dcp_rank)


def pack_prefill_rows(latent, rope):
    n = latent.shape[0]
    packed = torch.empty((n + 1, ROW_BYTES), device=latent.device, dtype=torch.uint8)
    slots = torch.arange(1, n + 1, device=latent.device, dtype=torch.int32)
    store_rows(packed, slots, latent, rope, dcp_size=1, dcp_rank=0)
    return packed[1:]


def store_packed_prefill_rows(cache, loc, packed):
    if (packed.shape != (loc.numel(), ROW_BYTES) or packed.dtype != torch.uint8
            or not packed.is_contiguous() or cache.shape[-1] != ROW_BYTES
            or not cache.is_contiguous() or not loc.is_contiguous()
            or loc.dtype not in (torch.int32, torch.int64)):
        raise ValueError('Invalid HY4 Prefill packed KV store layout')
    if loc.numel():
        _scatter_packed[(loc.numel(),)](packed, loc, cache.view(torch.uint8))
