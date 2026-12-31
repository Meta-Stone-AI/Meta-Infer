"""Packed local partial attention for DCP. The caller folds the HY4 sink."""

import torch
from flashinfer.mla._sparse_mla_sm120 import (
    _MODEL_TYPE_GLM_NSA,
    sparse_mla_sm120_decode_dsv3_2,
)


def partial(q_nope, q_rope, cache, indices, lengths, scale):
    query = torch.cat((q_nope, q_rope), dim=-1)
    rows, heads, _ = query.shape
    splits = indices.shape[-1] // 64
    out = query.new_empty((rows, heads, 512))
    lse = query.new_empty((rows, heads), dtype=torch.float32)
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
        model_type=_MODEL_TYPE_GLM_NSA,
        chunks_per_block=1,
    )
    return out, lse
