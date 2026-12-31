"""GLM DSA cache rows for the SM120 packed sparse MLA kernels."""

import torch
import triton
import triton.language as tl


LATENT_SIZE = 512
ROPE_SIZE = 64
BLOCK_SCALE_OFFSET = 256
MLA_SCALE_OFFSET = 320
ROPE_OFFSET = 336
ROW_BYTES = 464


@triton.jit
def _e2m1_code(value):
    # Nearest E2M1 with ties going to the even magnitude code.
    a = tl.abs(value)
    magnitude = (
        (a > 0.25).to(tl.uint8)
        + (a >= 0.75).to(tl.uint8)
        + (a > 1.25).to(tl.uint8)
        + (a >= 1.75).to(tl.uint8)
        + (a > 2.5).to(tl.uint8)
        + (a >= 3.5).to(tl.uint8)
        + (a > 5.0).to(tl.uint8)
    )
    return magnitude | tl.where(value < 0, 8, 0).to(tl.uint8)


@triton.jit
def _refine_scale(blocks, scale):
    """Fit one block scale to the nearest E2M1 magnitudes."""
    magnitude = tl.abs(blocks)
    code = _e2m1_code(magnitude / scale[:, None]).to(tl.int32)
    level = tl.where(
        code < 4,
        0.5 * code,
        (1.0 + 0.5 * (code & 1)) * tl.where(code < 6, 2.0, 4.0),
    )
    numerator = tl.sum(magnitude * level, axis=1)
    denominator = tl.maximum(tl.sum(level * level, axis=1), 1.0)
    return tl.maximum(numerator / denominator, 1.0e-8)


@triton.jit
def _store_rows(
    latent,
    rope,
    loc,
    payload,
    half_scales,
    fp32_scales,
    rope_out,
    LATENT_STRIDE: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    DCP_SIZE: tl.constexpr,
    DCP_RANK: tl.constexpr,
    SKIP_INDEX: tl.constexpr,
    CONTIGUOUS: tl.constexpr,
    LATENT_SIZE: tl.constexpr,
    ROPE_SIZE: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    BLOCK_SCALE_OFFSET: tl.constexpr,
    MLA_SCALE_OFFSET: tl.constexpr,
    ROPE_OFFSET: tl.constexpr,
):
    row = tl.program_id(0)
    destination = row if CONTIGUOUS else tl.load(loc + row).to(tl.int64)
    if (destination != SKIP_INDEX) & (destination % DCP_SIZE == DCP_RANK):
        destination = destination // DCP_SIZE
        offset = tl.arange(0, LATENT_SIZE)
        values = tl.load(latent + row * LATENT_STRIDE + offset).to(tl.float32)
        blocks = tl.reshape(values, (32, 16))
        scale = tl.maximum(tl.max(tl.abs(blocks), axis=1) / 6.0, 1.0e-8)
        scale = _refine_scale(blocks, scale)
        # Keep the old codec's BF16 scale round-trip before converting to the
        # per-128 FP8 compute scale shared by sparse MLA QK and PV.
        absolute_scale = scale.to(tl.bfloat16).to(tl.float32)
        mla_scale = tl.maximum(
            tl.max(tl.reshape(absolute_scale, (4, 8)), axis=1) * (6.0 / 448.0),
            1.0e-8,
        )
        normalized = tl.reshape(
            tl.reshape(absolute_scale, (4, 8)) / mla_scale[:, None], (32,)
        )
        codes = _e2m1_code(blocks / scale[:, None])
        low, high = tl.split(tl.reshape(codes, (256, 2)))
        tl.store(
            payload + destination * ROW_BYTES + tl.arange(0, 256), low | (high << 4)
        )
        tl.store(
            half_scales
            + (destination * ROW_BYTES + BLOCK_SCALE_OFFSET) // 2
            + tl.arange(0, 32),
            normalized.to(tl.float16),
        )
        tl.store(
            fp32_scales
            + (destination * ROW_BYTES + MLA_SCALE_OFFSET) // 4
            + tl.arange(0, 4),
            mla_scale,
        )
        rope_offset = tl.arange(0, ROPE_SIZE)
        tl.store(
            rope_out + (destination * ROW_BYTES + ROPE_OFFSET) // 2 + rope_offset,
            tl.load(rope + row * ROPE_STRIDE + rope_offset),
        )


def store_rows(
    cache: torch.Tensor,
    loc: torch.Tensor | None,
    latent: torch.Tensor,
    rope: torch.Tensor,
    *,
    dcp_size: int = 1,
    dcp_rank: int = 0,
    skip_index: int = 0,
) -> None:
    """Encode local rows directly at their physical destination slots."""
    rows = latent.shape[0] if loc is None else loc.numel()
    if rows == 0:
        return
    contiguous = loc is None
    latent = latent.reshape(rows, LATENT_SIZE)
    rope = rope.reshape(rows, ROPE_SIZE)
    if (
        cache.dtype != torch.uint8
        or cache.shape[-1] != ROW_BYTES
        or cache.stride(0) != ROW_BYTES
        or cache.stride(-1) != 1
        or latent.stride(-1) != 1
        or rope.stride(-1) != 1
        or rope.dtype != torch.bfloat16
        or (
            loc is not None
            and (
                loc.ndim != 1
                or loc.stride(0) != 1
                or loc.dtype not in (torch.int32, torch.int64)
                or loc.device != cache.device
            )
        )
        or (contiguous and (dcp_size != 1 or cache.shape[0] != rows))
        or not 0 <= dcp_rank < dcp_size
        or not cache.device == latent.device == rope.device
    ):
        raise ValueError("invalid GLM DSA packed cache writer inputs")
    _store_rows[(rows,)](
        latent,
        rope,
        latent if contiguous else loc,
        cache,
        cache.view(torch.float16),
        cache.view(torch.float32),
        cache.view(torch.bfloat16),
        latent.stride(0),
        rope.stride(0),
        dcp_size,
        dcp_rank,
        -1 if contiguous else skip_index,
        contiguous,
        LATENT_SIZE,
        ROPE_SIZE,
        ROW_BYTES,
        BLOCK_SCALE_OFFSET,
        MLA_SCALE_OFFSET,
        ROPE_OFFSET,
        num_warps=4,
    )


def pack_rows(latent: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Encode a contiguous append for the existing prefill CP collective."""
    packed = torch.empty(
        (latent.shape[0], 1, ROW_BYTES), dtype=torch.uint8, device=latent.device
    )
    store_rows(packed, None, latent, rope)
    return packed
