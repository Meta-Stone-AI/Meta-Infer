"""DSV4.1 CP MoE combine: opt-in FP8 quant-wire reduce-scatter (site "cp_rs").

This follows the GLM-5.3 context-parallel reduce-scatter pattern. Each
rank quantizes its post-expert partials in groups of 128 values per token
using FP8 E4M3. One all-to-all delivers every rank's partials for the
local token rows. Accumulate in FP32 before casting the result to BF16.

At a hidden size of 5120, each row carries 5120 bytes of payload and
40 four-byte scales, or 5280 bytes in total (51.56% of a BF16 row).

NOT bitwise-equal to the NCCL BF16 reduce-scatter it replaces: the
partials are quantized per group on every rank and summed in FP32.
Gated by ``METAINFER_DSV41_ENABLE_CP_RS_QUANT=1``. The contract is evaluated
identically on all ranks BEFORE any communication and falls open to
the original collective; CUDA-graph capture is excluded so captured
decode keeps the recorded original path.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

_GROUP_SIZE = 128
_SUPPORTED_CP = (2, 4, 8)
# Big prefill ARs only: 8M elements = 16 MiB bf16. Embedding/Engram
# reassembly ARs are 160-200M elements; decode ARs are far below the gate.
_AR_MIN_NUMEL = 8 * 1024 * 1024
_engaged = {"logged": False, "calls": 0}
_ar_engaged = {"logged": False, "calls": 0}
_ag_engaged = {"logged": False, "calls": 0}


def _enabled() -> bool:
    return os.environ.get("METAINFER_DSV41_ENABLE_CP_RS_QUANT", "0") == "1"


def _ar_enabled() -> bool:
    return os.environ.get("METAINFER_DSV41_ENABLE_CP_AR_QUANT", "0") == "1"


def _ag_enabled() -> bool:
    return os.environ.get("METAINFER_DSV41_ENABLE_CP_AG_QUANT", "0") == "1"


def _contract(full: torch.Tensor, cp_size: int) -> bool:
    """Deterministic, shape-only admission so every rank decides alike."""
    return (
        full.is_cuda
        and full.dim() == 2
        and full.dtype == torch.bfloat16
        and full.is_contiguous()
        and full.shape[-1] % _GROUP_SIZE == 0
        and full.shape[0] % cp_size == 0
        and full.shape[0] // cp_size > 0
        and cp_size in _SUPPORTED_CP
        and (
            not torch.cuda.is_initialized()
            or not torch.cuda.is_current_stream_capturing()
        )
    )


def _quant(full: torch.Tensor):
    """Per-token-group FP8 E4M3 quantization of the full partial."""
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    x_q, x_s = sglang_per_token_group_quant_fp8(full, _GROUP_SIZE)
    if not x_s.is_contiguous():
        x_s = x_s.contiguous()
    return x_q, x_s


_TRITON_ACC = None


def _triton_accumulate(out_q, out_s, cp_size, local_rows, groups):
    """Fused dequant+accumulate: read cp_size fp8 chunks + scales, write BF16."""
    global _TRITON_ACC
    if _TRITON_ACC is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _acc_kernel(q_ptr, s_ptr, o_ptr, GRP, CP: tl.constexpr, GS: tl.constexpr):
            pid = tl.program_id(0)
            offs = tl.arange(0, GS)
            acc = tl.zeros((GS,), dtype=tl.float32)
            for j in tl.static_range(CP):
                q = tl.load(q_ptr + j * GRP * GS + pid * GS + offs).to(tl.float32)
                s = tl.load(s_ptr + j * GRP + pid)
                acc += q * s
            tl.store(o_ptr + pid * GS + offs, acc.to(tl.bfloat16))

        _TRITON_ACC = _acc_kernel
    out = torch.empty(
        local_rows * groups * _GROUP_SIZE,
        dtype=torch.bfloat16,
        device=out_q.device,
    )
    grid = (local_rows * groups,)
    _TRITON_ACC[grid](out_q, out_s, out, local_rows * groups, CP=cp_size, GS=_GROUP_SIZE)
    return out.view(local_rows, groups * _GROUP_SIZE)


def _accumulate(out_q: torch.Tensor, out_s: torch.Tensor, cp_size: int) -> torch.Tensor:
    """Dequant the exchanged chunks (source-rank order) and sum in FP32."""
    rows, hidden = out_q.shape
    local_rows = rows // cp_size
    groups = hidden // _GROUP_SIZE
    try:
        return _triton_accumulate(out_q, out_s, cp_size, local_rows, groups)
    except Exception:
        logger.debug(
            "DSV41_CP_RS_QUANT triton accumulate unavailable; vectorized fallback",
            exc_info=True,
        )
    qf = out_q.view(cp_size, local_rows, groups, _GROUP_SIZE).to(torch.float32)
    sf = out_s.view(cp_size, local_rows, groups, 1)
    acc = (qf * sf).sum(dim=0)
    return acc.view(local_rows, hidden).to(torch.bfloat16)


def _quant_wire_rs_core(full, group, cp_size):
    """Contract-checked quant-wire reduce-scatter core (no env gate)."""
    if not _contract(full, cp_size):
        return None
    x_q, x_s = _quant(full)
    out_q = torch.empty_like(x_q)
    out_s = torch.empty_like(x_s)
    # FP8 E4M3 travels as raw uint8 bytes; scales stay FP32.
    group.all_to_all_single(out_q.view(torch.uint8), x_q.view(torch.uint8))
    group.all_to_all_single(out_s, x_s)
    return _accumulate(out_q, out_s, cp_size)


def quant_wire_reduce_scatter(full: torch.Tensor, group, cp_size: int, cp_rank: int):
    """Reduce-scatter ``full`` onto this rank's slice over an FP8 quant wire.

    Returns a new BF16 tensor holding the cross-rank sum for this rank's
    rows, or ``None`` when the contract does not hold (the caller then
    keeps its original NCCL reduce-scatter).
    """
    if not _enabled() or not _contract(full, cp_size):
        return None
    result = _quant_wire_rs_core(full, group, cp_size)
    if result is None:
        return None

    rows, hidden = full.shape
    if not _engaged["logged"]:
        _engaged["logged"] = True
        logger.info(
            "DSV41_CP_RS_QUANT engaged cp_rank=%s shape=(%d, %d) cp_size=%d "
            "group=%d wire_pct=%.2f",
            cp_rank,
            rows,
            hidden,
            cp_size,
            _GROUP_SIZE,
            100.0 * (hidden + (hidden // _GROUP_SIZE) * 4) / (2 * hidden),
        )
    _engaged["calls"] += 1
    return result


def _dequant_chunk(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Dequant one (rows, hidden) fp8 chunk with (rows, groups) scales."""
    rows, hidden = q.shape
    groups = hidden // _GROUP_SIZE
    return (
        q.view(rows, groups, _GROUP_SIZE).to(torch.float32) * s.view(rows, groups, 1)
    ).view(rows, hidden).to(torch.bfloat16)


def quant_wire_all_reduce(full: torch.Tensor, group):
    """All-reduce via quant reduce-scatter + quant all-gather (two-stage).

    Wire bytes are ~50% of the bf16 ring all-reduce (140+140 MiB per rank
    at the 320 MiB shapes vs 560 MiB). Stage 1 sums each rank's slice over
    the FP8 wire; stage 2 re-quantizes the summed slices and ring-gathers
    them, so every rank assembles the same full tensor. NOT bitwise-equal
    to the NCCL bf16 sum (two quant hops); gated by
    ``METAINFER_DSV41_ENABLE_CP_AR_QUANT`` and the big-tensor size gate, fail-open.
    """
    if not _ar_enabled() or full.numel() < _AR_MIN_NUMEL:
        return None
    if not full.is_contiguous():
        # e.g. Engram _owned_rows output: a row slice. The 384 MiB copy costs
        # ~0.25 ms against the ~8 ms collective it unlocks.
        full = full.contiguous()
    if not _contract(full, group.world_size):
        return None
    w = group.world_size
    local = _quant_wire_rs_core(full, group, w)
    if local is None:
        return None
    q2, s2 = _quant(local)
    out_q = q2.new_empty((w * q2.numel(),), dtype=q2.dtype).view(w, *q2.shape)
    out_s = s2.new_empty((w * s2.numel(),), dtype=s2.dtype).view(w, *s2.shape)
    group.all_gather_into_tensor(out_q, q2)
    group.all_gather_into_tensor(out_s, s2)
    result = torch.cat(
        [_dequant_chunk(out_q[j], out_s[j]) for j in range(w)], dim=0
    )
    if not _ar_engaged["logged"]:
        _ar_engaged["logged"] = True
        logger.info(
            "DSV41_CP_AR_QUANT engaged shape=%s world=%d wire_pct=%.2f",
            tuple(full.shape),
            w,
            100.0
            * 2
            * (full.shape[-1] + (full.shape[-1] // _GROUP_SIZE) * 4)
            / (2 * full.shape[-1]),
        )
    _ar_engaged["calls"] += 1
    return result


def quant_wire_all_gather(local: torch.Tensor, group):
    """All-gather local rows over the FP8 quant wire (quant -> AG -> dequant).

    Wire bytes are ~50% of the bf16 all-gather at the 40 MiB/rank boundary
    shapes (the 17 short-tail-layer gathers per cold-128K request). The
    gathered tensor is bf16 with per-group quantization noise on every
    rank's contribution; gated by ``METAINFER_DSV41_ENABLE_CP_AG_QUANT`` plus the
    big-tensor size gate, fail-open, graph capture excluded.
    """
    if not _ag_enabled() or local.numel() < _AR_MIN_NUMEL:
        return None
    if local.dim() != 2 or local.dtype != torch.bfloat16 or not local.is_cuda:
        return None
    if local.shape[-1] % _GROUP_SIZE != 0:
        return None
    if not local.is_contiguous():
        local = local.contiguous()
    if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
        return None
    x_q, x_s = _quant(local)
    w = group.world_size
    out_q = x_q.new_empty((w * x_q.numel(),), dtype=x_q.dtype).view(w, *x_q.shape)
    out_s = x_s.new_empty((w * x_s.numel(),), dtype=x_s.dtype).view(w, *x_s.shape)
    group.all_gather_into_tensor(out_q.view(torch.uint8), x_q.view(torch.uint8))
    group.all_gather_into_tensor(out_s, x_s)
    result = torch.cat(
        [_dequant_chunk(out_q[j], out_s[j]) for j in range(w)], dim=0
    )
    if not _ag_engaged["logged"]:
        _ag_engaged["logged"] = True
        logger.info(
            "DSV41_CP_AG_QUANT engaged local_shape=%s world=%d",
            tuple(local.shape),
            w,
        )
    _ag_engaged["calls"] += 1
    return result
