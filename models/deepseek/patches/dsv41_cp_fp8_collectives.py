"""DeepSeek CP8 FP8 collectives adapted from the frozen dsv41_flash implementation.

Only large, aligned, eager BF16 inputs are eligible. The quantized sum is
not numerically identical to NCCL BF16. Once communication begins we never
catch an error and retry with another collective.
"""

import logging
import os

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8

for _kind, _expected in (("RS", "1"), ("AR", "1"), ("AG", "0")):
    if os.environ.get(f"METAINFER_DSV41_ENABLE_CP_{_kind}_QUANT") != _expected:
        raise RuntimeError(f"unexpected DeepSeek CP {_kind} policy")

_GROUP = 128
_seen = set()


def _report(message):
    if message not in _seen:
        _seen.add(message)
        logging.getLogger(__name__).info("DSV41 %s", message)


def _fixed_window_capture(x):
    if x.shape[1] != 5120 or not 64 <= x.shape[0] <= 6144 or x.shape[0] % 64:
        return False
    from sglang.srt import dsv41_prefill_segment

    return dsv41_prefill_segment.capturing()


def _enabled():
    return os.environ.get("METAINFER_DSV41_ENABLE_CP_RS_QUANT") == "1"


def _contract(x, size):
    return (
        size == 8
        and x.is_cuda
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.shape[0] > 0
        and x.shape[0] % size == 0
        and x.shape[1] == 5120
        and (not torch.cuda.is_current_stream_capturing() or _fixed_window_capture(x))
    )


def _quant(x):
    q, scales = sglang_per_token_group_quant_fp8(x.contiguous(), _GROUP)
    return q, scales.contiguous()


def _finish_exchange(q, scales, size):
    out = q.new_empty((q.shape[0] // size, q.shape[1]), dtype=torch.bfloat16)
    groups = out.numel() // _GROUP
    _accumulate[(groups,)](q, scales, out, groups, CP=size, WIDTH=_GROUP)
    return out


def _eligible(x, group):
    return (
        group.world_size == 8
        and x.is_cuda
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.shape[0] > 0
        and x.shape[0] % group.world_size == 0
        and x.shape[1] > 0
        and x.shape[1] % _GROUP == 0
        and (not torch.cuda.is_current_stream_capturing() or _fixed_window_capture(x))
    )


@triton.jit
def _accumulate(q, scale, output, groups, CP: tl.constexpr, WIDTH: tl.constexpr):
    block = tl.program_id(0)
    offsets = tl.arange(0, WIDTH)
    acc = tl.zeros((WIDTH,), dtype=tl.float32)
    for rank in tl.static_range(CP):
        source = rank * groups + block
        x = tl.load(q + source * WIDTH + offsets).to(tl.float32)
        acc += x * tl.load(scale + source)
    tl.store(output + block * WIDTH + offsets, acc.to(tl.bfloat16))


def _scatter(x, group):
    q, scales = sglang_per_token_group_quant_fp8(x.contiguous(), _GROUP)
    scales = scales.contiguous()
    shards = torch.empty_like(q)
    factors = torch.empty_like(scales)
    group.all_to_all_single(shards.view(torch.uint8), q.view(torch.uint8))
    group.all_to_all_single(factors, scales)
    out = x.new_empty((x.shape[0] // group.world_size, x.shape[1]))
    groups = out.numel() // _GROUP
    _accumulate[(groups,)](shards, factors, out, groups, CP=group.world_size, WIDTH=_GROUP)
    return out


def reduce_scatter(x, group):
    if not _eligible(x, group):
        _report("CP RS native for unaligned or graph inputs")
        return None
    local = _scatter(x, group)
    _report("CP RS FP8 engaged")
    return local


def all_reduce(x, group):
    # Only large embedding/Engram activations amortize the second quantization.
    if x.numel() < 8 * 1024 * 1024 or not _eligible(x, group):
        return None
    local = _scatter(x, group)
    q, scales = sglang_per_token_group_quant_fp8(local, _GROUP)
    scales = scales.contiguous()
    values = q.new_empty(x.shape)
    factors = scales.new_empty((x.shape[0], x.shape[1] // _GROUP))
    group.all_gather_into_tensor(values.view(torch.uint8), q.view(torch.uint8))
    group.all_gather_into_tensor(factors, scales)
    # Keep peak temporary storage bounded to one rank's slice.
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    for dst, payload, scale in zip(
        out.chunk(group.world_size), values.chunk(group.world_size), factors.chunk(group.world_size)
    ):
        dst.copy_((payload.float().view(*scale.shape, _GROUP) * scale[..., None]).view_as(dst))
    _report("CP AR FP8 engaged")
    return out
