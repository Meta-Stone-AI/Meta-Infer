"""PP1 CP8 MoE gather: E4M3FN values + per-group FP32 scales, rank-major output."""

import torch
import triton
import triton.language as tl


@triton.jit
def _encode(X, Q, S, G: tl.constexpr, T: tl.constexpr, H: tl.constexpr):
    # Each CTA processes T columns. Both Q and S view one contiguous byte buffer.
    row = tl.program_id(0) // (H // T)
    tile = tl.program_id(0) % (H // T)
    g = tile * (T // G) + tl.arange(0, T // G)
    idx = g[:, None] * G + tl.arange(0, G)[None, :]
    x = tl.load(X + row * H + idx).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    # Preserve zero groups and avoid denormal divisors.
    scale = tl.where(amax == 0.0, 1.0, tl.maximum(amax, 1.0e-30) / 448.0)
    y = tl.clamp(x / scale[:, None], -448.0, 448.0)
    stride: tl.constexpr = H + H // G * 4
    tl.store(Q + row * stride + idx, y.to(tl.float8e4nv))
    tl.store(S + row * (stride // 4) + H // 4 + g, scale)


@triton.jit
def _decode(Q, S, Y, G: tl.constexpr, T: tl.constexpr, H: tl.constexpr):
    row = tl.program_id(0) // (H // T)
    tile = tl.program_id(0) % (H // T)
    g = tile * (T // G) + tl.arange(0, T // G)
    idx = g[:, None] * G + tl.arange(0, G)[None, :]
    stride: tl.constexpr = H + H // G * 4
    q = tl.load(Q + row * stride + idx).to(tl.float32)
    scale = tl.load(S + row * (stride // 4) + H // 4 + g)
    tl.store(Y + row * H + idx, (q * scale[:, None]).to(tl.bfloat16))


def encode(x, group):
    assert x.ndim == 2 and x.dtype == torch.bfloat16 and x.is_contiguous()
    n, h = x.shape
    assert h == 6144 and group in (32, 64, 128, 256)
    packet = x.new_empty((n, h + 4 * (h // group)), dtype=torch.uint8)
    _encode[(n * 6,)](
        x, packet.view(torch.float8_e4m3fn), packet.view(torch.float32), group, 1024, 6144, num_warps=4
    )
    return packet


def decode(packet, group):
    n = packet.shape[0]
    y = packet.new_empty((n, 6144), dtype=torch.bfloat16)
    _decode[(n * 6,)](
        packet.view(torch.float8_e4m3fn), packet.view(torch.float32), y, group, 1024, 6144, num_warps=4
    )
    return y


_reported = False


def gather(x, all_gather, size, group):
    global _reported
    src = encode(x.contiguous(), group)
    dst = src.new_empty((size * src.shape[0], src.shape[1]))
    all_gather(dst, src)
    # Decode every rank, including self, to the same BF16 operands. Replacing
    # local rows with originals would give EP ranks inconsistent routing inputs.
    y = decode(dst, group)
    if not _reported:
        print(f"GLM54 FP8 MoE AG active group={group} bytes={src.shape[1]} rows={x.shape[0]}", flush=True)
        _reported = True
    return y
