"""Packed E2M1 latent KV for zero-RoPE GLM-5.3-Flash DSA."""
import triton
import triton.language as tl

LATENT = 512
GROUP = 16
SCALE_OFFSET = LATENT // 2
ROW_BYTES = SCALE_OFFSET + 2 * LATENT // GROUP


@triton.jit
def _store(X, Slots, Cache, x_stride: tl.constexpr, row_bytes: tl.constexpr,
           pairs_per_block: tl.constexpr, groups_per_row: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    if slot >= 0:
        group = tl.arange(0, groups_per_row)
        pair = group[:, None] * pairs_per_block + tl.arange(0, pairs_per_block)[None, :]
        lo = tl.load(X + row * x_stride + 2 * pair).to(tl.float32)
        hi = tl.load(X + row * x_stride + 2 * pair + 1).to(tl.float32)
        amax = tl.max(tl.maximum(tl.abs(lo), tl.abs(hi)), axis=1)
        scale = tl.maximum(amax / 6.0, 1e-12).to(tl.bfloat16)
        denom = scale.to(tl.float32)
        packed = tl.inline_asm_elementwise(
            "{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; cvt.u32.u8 $0, p; }",
            constraints="=r,f,f",
            args=[lo / denom[:, None], hi / denom[:, None]],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        ).to(tl.uint8)
        dst = Cache + slot * row_bytes
        tl.store(dst + pair, packed)
        scale_dst = (dst + pairs_per_block * groups_per_row).to(tl.pointer_type(tl.bfloat16))
        tl.store(scale_dst + group, scale)


@triton.jit
def _gather(Cache, Slots, Out, row_bytes: tl.constexpr, latent: tl.constexpr,
            group_size: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    pairs = tl.arange(0, latent // 2)
    src = Cache + tl.maximum(slot, 0) * row_bytes
    packed = tl.load(src + pairs).to(tl.uint32)
    scale_src = (src + latent // 2).to(tl.pointer_type(tl.bfloat16))
    scale = tl.load(scale_src + pairs // (group_size // 2)).to(tl.float32)
    halves = tl.inline_asm_elementwise(
        "{ .reg .b8 p; cvt.u8.u32 p, $1; cvt.rn.f16x2.e2m1x2 $0, p; }",
        constraints="=r,r", args=[packed], dtype=tl.uint32, is_pure=True, pack=1,
    )
    lo = halves.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * scale
    hi = (halves >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * scale
    tl.store(Out + row * latent + 2 * pairs, tl.where(slot >= 0, lo, 0))
    tl.store(Out + row * latent + 2 * pairs + 1, tl.where(slot >= 0, hi, 0))


def store_rows(cache, slots, latent):
    assert cache.shape[-1] == ROW_BYTES and cache.is_contiguous()
    latent = latent.view(-1, LATENT)
    slots = slots.view(-1)
    assert latent.shape[0] == slots.numel() and latent.stride(-1) == slots.stride(0) == 1
    if slots.numel():
        _store[(slots.numel(),)](
            latent, slots, cache, latent.stride(0), ROW_BYTES, GROUP // 2, LATENT // GROUP,
            num_warps=4,
        )


def gather_rows(cache, slots, out):
    slots = slots.reshape(-1)
    if slots.numel():
        _gather[(slots.numel(),)](cache, slots, out, ROW_BYTES, LATENT, GROUP, num_warps=4)
