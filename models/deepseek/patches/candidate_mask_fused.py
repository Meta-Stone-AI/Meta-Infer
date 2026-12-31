"""Fuse sequence-length and published-candidate filtering for paged logits."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mask_kernel(
    X,
    LENS,
    PUBLISHED,
    Y,
    WIDTH: tl.constexpr,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    LS0: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    HAS_PUBLISHED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = col < WIDTH
    length = tl.load(LENS + row * LS0)
    keep = in_bounds & (col < length)
    if HAS_PUBLISHED:
        allowed = tl.load(PUBLISHED + row * PS0 + col * PS1, mask=keep, other=0).to(tl.int1)
        keep = keep & allowed
    value = tl.load(X + row * XS0 + col * XS1, mask=keep, other=0).to(tl.float32)
    tl.store(Y + row * WIDTH + col, tl.where(keep, value, float("-inf")), mask=in_bounds)


def mask_candidate_logits(logits, seq_lens, published=None, *, tile=4096):
    """Return FP32 scores, preserving valid values and setting excluded scores to -inf."""
    assert logits.is_cuda and logits.ndim == 2
    assert tile in (1024, 4096)
    rows, width = logits.shape
    assert seq_lens.shape in ((rows,), (rows, 1))
    assert seq_lens.dtype in (torch.int32, torch.int64)
    assert seq_lens.device == logits.device
    assert logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
    if published is not None:
        assert published.dtype == torch.bool and published.ndim == 2
        assert published.device == logits.device
        assert published.shape[0] == rows and published.shape[1] >= width
    output = torch.empty((rows, width), dtype=torch.float32, device=logits.device)
    if rows and width:
        _mask_kernel[(rows, triton.cdiv(width, tile))](
            logits,
            seq_lens,
            logits if published is None else published,
            output,
            width,
            logits.stride(0),
            logits.stride(1),
            seq_lens.stride(0),
            0 if published is None else published.stride(0),
            0 if published is None else published.stride(1),
            published is not None,
            tile,
            num_warps=4,
        )
    return output
