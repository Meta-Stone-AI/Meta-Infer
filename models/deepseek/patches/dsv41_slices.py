"""CP8 FFN: prefetch the next activation while returning packed EP4 results.
A segment contains the same row range from every CP rank. Each rank
receives its partials in the exact original accumulation order. Reuse
the V7 wire codec and the native MXFP8 expert + shared path.
"""

import json
from pathlib import Path
import torch
import torch.distributed as dist

ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
QUALIFIED = set()
VETO = set()


def partition(rows, mode):
    # Keep internal cuts on 128-row boundaries. Only the last segment
    # can have incomplete scale tiles, as in the irregular CP8 path.
    assert rows % 8 == 0 and 1024 <= rows <= 4096
    if mode == 5:
        cuts = [rows // 256 * 128]
    elif mode == 6:
        edge = rows // 512 * 128
        cuts = [edge, (rows - edge) // 128 * 128]
    elif mode == 7:
        cuts = [round(i * rows / 384) * 128 for i in (1, 2)]
    else:
        raise ValueError(mode)
    bounds = [0] + cuts + [rows]
    sizes = [b - a for a, b in zip(bounds, bounds[1:])]
    assert min(sizes) >= 256 and all(n % 8 == 0 for n in sizes)
    return sizes


def metadata(packet, start, n, w, ids):
    # Avoid an intermediate copy of the entire metadata packet per slice.
    ks = w.shape[1]
    ki = ids.shape[1]
    m = 160 + ks * w.element_size()
    total = m + ki * ids.element_size()
    view = packet.view(8, w.shape[0], total)[:, start : start + n]
    return (
        view[:, :, :160].contiguous().view(8 * n, 160),
        view[:, :, 160:m].contiguous().view(w.dtype).view(8 * n, ks),
        view[:, :, m:].contiguous().view(ids.dtype).view(8 * n, ki),
    )


def exchange(packet, g):
    received = torch.empty_like(packet)
    handle = dist.all_to_all_single(received, packet, group=g, async_op=True)
    return handle, packet, received


def pipeline(q, sf, sizes, g, route, compute):
    from flashinfer import block_scale_interleave
    from sglang.srt import dsv41_transfer
    from sglang.srt.dsv41_waves import _collect, _packet

    inputs = q.split(sizes, dim=0)
    # First collect pays for the router on the local BF16 rows.
    pulls = [_collect(inputs[0], g)]
    weights, ids = route()
    meta = _collect(_packet(sf, weights, ids), g)
    pulls.append(_collect(inputs[1], g))
    meta[0].wait()
    ret = []
    out = torch.empty(q.shape, device=q.device, dtype=torch.bfloat16)

    def finish(i):
        ticket = ret[i]
        ticket[0].wait()
        dst = out.narrow(0, sum(sizes[:i]), sizes[i])
        dsv41_transfer.finish(ticket[2], dst=dst)

    start = 0
    for i, n in enumerate(sizes):
        pulls[i][0].wait()
        linear, w, t = metadata(meta[1], start, n, weights, ids)
        sfpart = block_scale_interleave(linear)
        if i + 2 < len(inputs):
            pulls.append(_collect(inputs[i + 2], g))
        packet = compute(pulls[i][1], sfpart, w, t)
        ret.append(exchange(packet, g))
        # The prior return and the next gather are enqueued ahead
        # of this one. Consume them only after launching all GEMMs.
        if i:
            finish(i - 1)
        start += n
    finish(len(ret) - 1)
    return out


def run(layer, x, batch, ids, gids, reference, mode):
    from sglang.srt import dsv41_schedule, dsv41_transfer

    rows, h = x.shape
    # Only the full 32K block beat both serial controls. Keep all
    # partial blocks on the unchanged path even near the upper end.
    if mode == 8:
        if rows != 4096:
            return None
        mode = 7
    if (
        rows < 1024
        or rows > 4096
        or rows % 8
        or h != 5120
        or not x.is_cuda
        or torch.cuda.is_current_stream_capturing()
        or gids is None
        or gids.shape[0] != rows * 8
        or dsv41_schedule.CONFIG["packed"] != 1
        or dsv41_transfer.MODE != 2
    ):
        return None
    from sglang.srt.layers.dsv41_cp_fp8_collectives import _enabled
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if not _enabled() or p.pp_size != 1 or p.tp_size != 8 or p.moe_ep_size != 4:
        return None
    if p.attn_cp_rank != p.tp_rank or p.attn_cp_group.world_size != 8:
        return None
    from flashinfer import mxfp8_quantize
    from sglang.srt import dsv41_context_parallel
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.runtime_context import get_forward

    sizes = partition(rows, mode)
    key = (layer.layer_id, tuple(sizes))
    if key in VETO:
        return None
    m = layer.mlp
    alpha = 1.0 if m.experts.should_fuse_routed_scaling_factor_in_topk else float(m.routed_scaling_factor)
    if alpha not in (1.0, 1.5):
        return None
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
            return dsv41_transfer.pack(routed, shared, alpha)

    q, sf = mxfp8_quantize(x, is_sf_swizzled_layout=False, alignment=32)
    group = p.attn_cp_group.device_group
    result = pipeline(q, sf, sizes, group, route, compute)
    audit = dsv41_schedule.diagnostic(ROOT / "prefill-check")
    if key in QUALIFIED and not audit:
        return result
    ref = reference(layer, x, batch, ids, gids)
    assert ref.shape == result.shape == x.shape and ref.dtype == result.dtype == torch.bfloat16
    diff = (ref.view(torch.int16) != result.view(torch.int16)).sum()
    dist.all_reduce(diff, group=group)
    bad = int(diff.item())
    with (ROOT / f"slices-{p.tp_rank}.jsonl").open("a") as f:
        print(
            json.dumps(
                dict(
                    layer=layer.layer_id,
                    mode=mode,
                    sizes=sizes,
                    rows=rows,
                    checked=8 * ref.numel(),
                    bad=bad,
                    audit=audit,
                )
            ),
            file=f,
        )
    if bad:
        VETO.add(key)
    else:
        QUALIFIED.add(key)
    return ref
