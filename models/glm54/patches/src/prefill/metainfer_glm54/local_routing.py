"""Rank-local BF16 gating before compressed CP8 MoE communication."""

import torch
from metainfer_glm54.fp8_all_gather import encode, decode


def exchange(x, tw, ti, ag, group=64, extra=None):
    assert x.shape[0] == tw.shape[0] == ti.shape[0] and tw.ndim == ti.ndim == 2
    parts = [
        encode(x.contiguous(), group),
        tw.contiguous().view(torch.uint8),
        ti.contiguous().view(torch.uint8),
    ]
    if extra is not None:
        parts.append(extra.contiguous().view(torch.uint8).view(x.shape[0], -1))
    sizes = [t.shape[1] for t in parts]
    packed = torch.cat(parts, dim=1)
    full = packed.new_empty((x.shape[0] * 8, packed.shape[1]))
    ag(full, packed)
    fields = full.split(sizes, dim=1)
    y = decode(fields[0].contiguous(), group)
    wt = fields[1].contiguous().view(tw.dtype)
    ids = fields[2].contiguous().view(ti.dtype)
    pk = (
        None
        if extra is None
        else fields[3].contiguous().view(extra.dtype).view(8 * extra.shape[0], *extra.shape[1:])
    )
    return y, wt, ids, pk


def routed(m, x, batch, p):
    from sglang.srt.layers.moe.topk import StandardTopKOutput, StandardTopKOutputPacked, TopKOutputFormat

    if not (
        p.pp_size == 3
        and p.pp_rank == 1
        and p.attn_cp_size == 8
        and p.attn_tp_size == 1
        and batch.forward_mode.is_context_parallel_extend()
        and x.ndim == 2
        and x.shape[1] == 6144
        and x.dtype == torch.bfloat16
        and 384 <= x.shape[0] <= 4096
        and not m._enable_a2a_moe
        and not getattr(m, "is_hash", False)
        and not any(v is not None for v in (getattr(batch, "mm_inputs", None) or ()))
        and not torch.cuda.is_current_stream_capturing()
    ):
        return None
    top = m.gate_and_topk(x, None, None, False)
    if top.format != TopKOutputFormat.STANDARD:
        return None
    pk = top.packed_topk_ids if isinstance(top, StandardTopKOutputPacked) else None
    from metainfer_glm54.loop_collectives import maybe_ag

    y, w, i, q = maybe_ag(
        p.attn_cp_group,
        x,
        top.topk_weights,
        top.topk_ids,
        pk,
        lambda: exchange(x, top.topk_weights, top.topk_ids, p.attn_cp_group.all_gather_into_tensor, extra=pk),
    )
    result = (
        StandardTopKOutput(w, i, None)
        if q is None
        else StandardTopKOutputPacked(topk_weights=w, topk_ids=i, router_logits=None, packed_topk_ids=q)
    )
    y._glm54_route = result
    if not getattr(m, "_glm54_route_seen", False):
        m._glm54_route_seen = True
        print(f"GLM54 local BF16 route layer={m.layer_id} cp={p.attn_cp_rank} rows={x.shape[0]}", flush=True)
    return y
