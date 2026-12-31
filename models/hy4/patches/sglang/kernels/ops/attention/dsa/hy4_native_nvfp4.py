"""Packed local partial attention for DCP. Fold a local sink only on the owning rank."""

import logging
import os

import torch
from torch.nn.functional import pad
from flashinfer.mla._sparse_mla_sm120 import (
    _MODEL_TYPE_GLM_NSA,
    sparse_mla_sm120_decode_dsv3_2,
)


_CHUNKS_PER_BLOCK_BY_ROWS = {12: 3, 16: 3, 20: 4, 24: 4, 32: 6, 48: 8, 64: 4, 80: 4, 96: 6, 112: 8, 120: 8, 128: 8}
_LOGGER = logging.getLogger(__name__)
_LOGGED_CONFIGS = set()


def partial(q_nope, q_rope, cache, indices, lengths, scale, *, sink=None, sink_rank=0):
    query = torch.cat((q_nope, q_rope), dim=-1)
    rows, heads, _ = query.shape
    splits = indices.shape[-1] // 64
    out = query.new_empty((rows, heads, 512))
    lse = query.new_empty((rows, heads), dtype=torch.float32)
    if sink is not None:
        # Each head receives its sink from exactly one DCP rank.
        left = sink_rank * sink.numel()
        sink = pad(sink, (left, heads - left - sink.numel()), value=float("-inf"))
    cpb = _CHUNKS_PER_BLOCK_BY_ROWS.get(rows) if os.getenv("METAINFER_HY4_ENABLE_DCP4_OPTIMIZATIONS") == "1" and indices.shape[-1] == 2048 else None
    config = (rows, cpb or 1, sink is not None)
    if config not in _LOGGED_CONFIGS:
        _LOGGED_CONFIGS.add(config)
        _LOGGER.info("HY4 native DCP MLA rows=%d cpb=%d fused_sink=%s", *config)
    if cpb is not None:
        from flashinfer.mla._sparse_mla_sm120 import _get_sparse_mla_sm120_decode_module

        # Bound scratch from the full TopK capacity, including all keys on one rank.
        compact_splits = (splits + cpb - 1) // cpb
        _get_sparse_mla_sm120_decode_module().sparse_mla_sm120_decode_dsv3_2(
            query,
            cache.view(torch.uint8).view(-1, 64, 1, 432),
            indices.contiguous(),
            query.new_empty((rows, heads, compact_splits, 512)),
            lse.new_empty((rows, heads, compact_splits)),
            out,
            lse,
            compact_splits,
            float(scale),
            lengths.contiguous(),
            sink,
            _MODEL_TYPE_GLM_NSA,
            cpb,
            1.0,
        )
        return out, lse

    sparse_mla_sm120_decode_dsv3_2(
        query,
        cache.view(torch.uint8).view(-1, 64, 1, 432),
        indices.contiguous(),
        query.new_empty((rows, heads, splits, 512)),
        lse.new_empty((rows, heads, splits)),
        out,
        lse,
        float(scale),
        topk_length=lengths.contiguous(),
        attn_sink=sink,
        model_type=_MODEL_TYPE_GLM_NSA,
        chunks_per_block=1,
    )
    return out, lse
