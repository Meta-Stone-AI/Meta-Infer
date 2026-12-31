"""CP8 prefill. Pipeline the two existing transfers around MoE matmuls.

The gate sees the original shape and row. Expert inputs are quantized once,
in their native MXFP8 format. The return wire is the existing per-group
E4M3 + fp32 format. No token is rerouted, dropped, or combined out of rank
order. A newly used expert batch size needs bytewise qualification.
"""

from pathlib import Path
import json
import torch
import torch.distributed as dist

ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
QUALIFIED = set()
VETO = set()


def _collect(src, group):
    # Holding both endpoints until Work.wait() keeps NCCL's side stream and
    # the allocator in agreement even if record_stream avoidance is enabled.
    assert src.ndim == 2 and src.is_contiguous()
    out = src.new_empty((8 * src.shape[0], src.shape[1]))
    work = dist.all_gather_into_tensor(
        out.view(torch.uint8), src.view(torch.uint8), group=group, async_op=True
    )
    return work, out, src


def _exchange(partial, group):
    from sglang.srt.layers.dsv41_cp_fp8_collectives import _quant, _contract

    assert _contract(partial, 8)
    q, s = _quant(partial)
    q2 = torch.empty_like(q)
    s2 = torch.empty_like(s)
    a = dist.all_to_all_single(q2.view(torch.uint8), q.view(torch.uint8), group=group, async_op=True)
    b = dist.all_to_all_single(s2, s, group=group, async_op=True)
    return a, b, q2, s2, q, s


def _finish(ticket):
    from sglang.srt.layers.dsv41_cp_fp8_collectives import _finish_exchange

    a, b, q2, s2, _, _ = ticket
    a.wait()
    b.wait()
    return _finish_exchange(q2, s2, 8)


def _packet(sf, weights, ids):
    assert sf.numel() == weights.shape[0] * 160 and sf.element_size() == 1
    assert weights.shape == ids.shape and ids.ndim == 2
    sw = sf.contiguous().view(torch.uint8).view(weights.shape[0], 160)
    return torch.cat((sw, weights.contiguous().view(torch.uint8), ids.contiguous().view(torch.uint8)), dim=1)


def _metadata(buffer, part, parts, weights, ids):
    from flashinfer import block_scale_interleave

    rows = weights.shape[0] // parts
    packet = buffer.view(8, parts, rows, -1)[:, part].reshape(8 * rows, -1)
    m = 160 + weights.shape[1] * weights.element_size()
    return (
        block_scale_interleave(packet[:, :160].contiguous()),
        packet[:, 160:m].contiguous().view(weights.dtype),
        packet[:, m:].contiguous().view(ids.dtype),
    )


def pipeline(q, sf, parts, group, route, compute):
    """The launch order is identical for all eight ranks and all data."""
    assert parts in (2, 3, 4) and q.shape[0] % parts == 0
    chunks = q.chunk(parts, dim=0)
    ag = [_collect(chunks[0], group)]
    weights, ids = route()
    meta = _collect(_packet(sf, weights, ids), group)
    # Queue chunk 1 before consumption of chunk 0. Metadata for ALL chunks
    # is already in flight, so there is no inter-rank host synchronization.
    ag.append(_collect(chunks[1], group))
    meta[0].wait()
    combines = []
    result = []
    for i in range(parts):
        if i >= 1 and i + 1 < parts:
            ag.append(_collect(chunks[i + 1], group))
        ag[i][0].wait()
        scale, w, t = _metadata(meta[1], i, parts, weights, ids)
        ans = compute(ag[i][1], scale, w, t)
        # Exchange of i is enqueued behind gather of i+1 on NCCL's
        # communication stream. Only wait after enqueueing the next GEMMs.
        combines.append(_exchange(ans, group))
        if i:
            result.append(_finish(combines[i - 1]))
    result.append(_finish(combines[-1]))
    return torch.cat(result, dim=0)


def _run(layer, x, gids, parts, p):
    from flashinfer import mxfp8_quantize
    from sglang.srt import dsv41_context_parallel
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.models.deepseek_v2 import maybe_fuse_routed_scale_and_shared_add
    from sglang.srt.runtime_context import get_forward

    m = layer.mlp
    rows, h = x.shape
    offset = p.attn_cp_rank * rows

    def route():
        matrix = x.new_zeros((rows * 8, h))
        matrix[offset : offset + rows].copy_(x)
        logits = m.gate(matrix)[offset : offset + rows].contiguous()
        local_ids = gids[offset : offset + rows].contiguous()
        a = dsv41_context_parallel._topk(m, x, logits, local_ids)
        return a.topk_weights, a.topk_ids

    def compute(q, sf, weights, ids):
        dispatch = StandardDispatchOutput(
            hidden_states=q, hidden_states_scale=sf, topk_output=StandardTopKOutput(weights, ids, None)
        )
        with get_forward().scoped(mlp_reduce_scatter=True):
            routed = m.experts.quant_method.apply(m.experts, dispatch).hidden_states
            shared = m._forward_shared_experts(q, pre_quant_input=Mxfp8SwizzledInput(q, sf))
            return maybe_fuse_routed_scale_and_shared_add(m.experts, routed, shared, m.routed_scaling_factor)

    q, sf = mxfp8_quantize(x, is_sf_swizzled_layout=False, alignment=32)
    return pipeline(q, sf, parts, p.attn_cp_group.device_group, route, compute)


def run(layer, x, batch, ids, gids, reference):
    """Called only after the existing CP8, EP4, CP-prefill eligibility test."""
    from sglang.srt import dsv41_schedule

    mode = dsv41_schedule.CONFIG["waves"]
    if mode >= 5:
        from sglang.srt import dsv41_slices

        return dsv41_slices.run(layer, x, batch, ids, gids, reference, mode)
    rows = x.shape[0]
    if not mode or rows < 1024 or rows > 4096 or torch.cuda.is_current_stream_capturing():
        return None
    from sglang.srt.layers.dsv41_cp_fp8_collectives import _enabled
    from sglang.srt.runtime_context import get_parallel

    if not _enabled() or gids is None or gids.shape[0] != 8 * rows:
        return None
    parts = mode
    if mode == 1:
        parts = 2 if rows <= 2048 else 4
    if rows % (128 * parts):
        return None
    p = get_parallel()
    if p.pp_size != 1 or p.tp_size != 8 or p.moe_ep_size != 4 or p.attn_cp_rank != p.tp_rank:
        return None
    shape = (parts, rows)
    if shape in VETO:
        return None
    key = (layer.layer_id, *shape)
    result = _run(layer, x, gids, parts, p)
    audit = dsv41_schedule.diagnostic(ROOT / "prefill-check")
    if key not in QUALIFIED or audit:
        ref = reference(layer, x, batch, ids, gids)
        assert ref.shape == result.shape == x.shape and ref.dtype == result.dtype == torch.bfloat16
        diff = (ref.view(torch.int16) != result.view(torch.int16)).sum()
        dist.all_reduce(diff, group=p.attn_cp_group.device_group)
        bad = int(diff.item())
        with (ROOT / f"waves-{p.tp_rank}.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        layer=layer.layer_id,
                        parts=parts,
                        rows=rows,
                        checked=8 * ref.numel(),
                        bad=bad,
                        audit=audit,
                    )
                ),
                file=f,
            )
        if bad:
            VETO.add(shape)
        else:
            QUALIFIED.add(key)
        return ref
    return result
