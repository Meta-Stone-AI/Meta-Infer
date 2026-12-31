"""Transport native MXFP8 over CP8. Optionally overlap payload gather and local routing."""

import contextvars
import hashlib
import os
from pathlib import Path

import torch

_NATIVE = contextvars.ContextVar("metainfer_cp_mxfp8_native", default=False)
_ENABLED = os.getenv("METAINFER_DSV41_ENABLE_CP_MXFP8", "0") == "1"
_EXTEND = int(os.getenv("METAINFER_DSV41_CP_IRREGULAR", "0"))
_PIPE = int(os.getenv("METAINFER_DSV41_CP_PIPELINE", "0"))
_DISABLED = False
# Mode 1 checks each first class, mode 2 checks EVERY invocation.
assert _EXTEND in (0, 1, 2) and _PIPE in (0, 1)
_SHARED_OVERLAP = os.getenv("METAINFER_DSV41_ENABLE_SHARED_OVERLAP", "0") == "1"
# Keep a persistent side stream. Creating a fresh stream per
# call forced the caching allocator to rebuild its per-stream pool and sync
# across streams every layer; one long-lived stream reaches steady state.
_OVERLAP_STREAM = None


def _overlap_stream():
    global _OVERLAP_STREAM
    if _OVERLAP_STREAM is None:
        _OVERLAP_STREAM = torch.cuda.Stream()
    return _OVERLAP_STREAM


_SEEN = set()


def enabled():
    return _ENABLED and (_EXTEND or _PIPE) and not _DISABLED and not _NATIVE.get()


def _graph_ok():
    if not torch.cuda.is_current_stream_capturing():
        return True
    from sglang.srt import dsv41_prefill_segment

    return dsv41_prefill_segment.capturing()


def eligible(m, x):
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if not (
        enabled()
        and get_moe_a2a_backend().is_none()
        and p.attn_cp_size == 8
        and p.attn_tp_size == 1
        and p.attn_dp_size == 1
        and p.tp_size == 8
        and p.moe_ep_size == 4
        and not m.is_nextn
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[1] == 5120
        and x.shape[0] >= 128
        and (_EXTEND if x.shape[0] % 128 else _PIPE)
        and x.shape[0] % 8 == 0
        and x.is_cuda
        and x.is_contiguous()
        and m.layer_id <= 20
        and _graph_ok()
    ):
        return False
    from sglang.srt.layers.quantization.mxfp8_input import accepts_mxfp8_swizzled_input

    e = m.experts
    qm = e.quant_method
    shared = m.shared_experts
    return (
        type(qm).__name__ == "Mxfp4FlashinferCutlassMoEMethod"
        and bool(getattr(qm, "_use_mxfp8_act_scaling", False))
        and isinstance(e.dispatcher, StandardDispatcher)
        and not e.moe_runner_config.apply_router_weight_on_input
        and not m._enable_a2a_moe
        and not m._fuse_shared_experts_inside_sbo
        and m.num_fused_shared_experts == 0
        and not m._shared_expert_tp1
        and shared is not None
        and accepts_mxfp8_swizzled_input(shared.gate_up_proj)
        and shared.gate_up_proj.quant_method.mxfp8_dense_backend.is_flashinfer_cutlass()
    )


def _record(layer, event):
    import logging

    logging.getLogger(__name__).info("DeepSeek CP layer %d %s", layer.layer_id, event)


def _reduce(out):
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.layers.dsv41_cp_fp8_collectives import reduce_scatter

    group = get_parallel().tp_group
    reduced = reduce_scatter(out, group)
    if reduced is not None:
        return reduced
    local = out.new_empty((out.shape[0] // group.world_size, out.shape[1]))
    group.reduce_scatter_tensor(local, out.contiguous())
    return local


def _gather(x):
    from sglang.srt.layers.dp_attention import attn_cp_all_gather_into_tensor
    from sglang.srt.runtime_context import get_parallel

    out = torch.empty(
        (x.shape[0] * get_parallel().attn_cp_size, *x.shape[1:]), dtype=x.dtype, device=x.device
    )
    # NCCL transports native FP8 payload/scales as bytes.
    inp = x.view(torch.uint8) if x.dtype == torch.float8_e4m3fn else x
    dst = out.view(torch.uint8) if x.dtype == torch.float8_e4m3fn else out
    attn_cp_all_gather_into_tensor(dst, inp)
    return out


def _topk(m, hidden, logits, input_ids_global):
    if not m.is_hash and m.gate.e_score_correction_bias_vl is not None:
        from sglang.srt.multimodal.dsv41.vl_routing import vision_topk

        return vision_topk(m, logits, input_ids_global, num_token_non_padded=None)
    kw = {"input_ids": input_ids_global} if m.is_hash else {}
    return m.topk(hidden, logits, num_token_non_padded=None, **kw)


def run(layer, x, batch, input_ids, input_ids_global):
    from sglang.srt import dsv41_schedule

    if layer.layer_id == 20 and dsv41_schedule.CONFIG["terminal"] >= 2:
        from sglang.srt import dsv41_terminal_projection

        terminal = dsv41_terminal_projection.CURRENT
        if terminal is not None and _EXTEND == 1 and _PIPE:
            # The call has already passed eligibility, including full global
            # input_ids, native TP8/EP4 and an even CP layout.
            assert x.shape[0] * 8 == terminal.n and not terminal.moe
            compact = x.index_select(0, terminal.take)
            terminal.moe = True
            return _serial(layer, compact, batch, input_ids, input_ids_global, x, terminal)
    if dsv41_schedule.CONFIG["waves"]:
        from sglang.srt import dsv41_waves

        out = dsv41_waves.run(layer, x, batch, input_ids, input_ids_global, _serial)
        if out is not None:
            return out
    return _serial(layer, x, batch, input_ids, input_ids_global)


def _serial(layer, x, batch, input_ids, input_ids_global, full=None, terminal=None):
    global _DISABLED
    from flashinfer import mxfp8_quantize, block_scale_interleave
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.models.deepseek_v2 import maybe_fuse_routed_scale_and_shared_add
    from sglang.srt.runtime_context import get_forward

    m = layer.mlp
    q_local, sf_local = mxfp8_quantize(x, is_sf_swizzled_layout=False, alignment=32)
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    parallel = get_parallel()
    rows = x.shape[0]
    # The next matmul consumes only local BF16. The gathered activation
    # comes into use after top-k, so launch its collective first. Keep both
    # source and destination alive through Work.wait on the consumer stream.
    ticket = None
    if _PIPE and not torch.cuda.is_current_stream_capturing():
        import torch.distributed as dist

        g = parallel.attn_cp_group
        assert g.world_size == 8 and g.rank_in_group == parallel.attn_cp_rank
        q = q_local.new_empty((rows * g.world_size, q_local.shape[1]))
        ticket = dist.all_gather_into_tensor(
            q.view(torch.uint8), q_local.view(torch.uint8), group=g.device_group, async_op=True
        )
    source = x if full is None else full
    gate_rows = source.shape[0]
    lo = parallel.attn_cp_rank * gate_rows
    padded = torch.zeros((gate_rows * 8, x.shape[1]), dtype=x.dtype, device=x.device)
    padded[lo : lo + gate_rows].copy_(source)
    logits_local = m.gate(padded)[lo : lo + gate_rows].contiguous()
    del padded
    local_ids = input_ids_global[lo : lo + gate_rows].contiguous() if input_ids_global is not None else None
    if terminal is not None:
        logits_local = logits_local.index_select(0, terminal.take)
        local_ids = local_ids.index_select(0, terminal.take)
    local_topk = _topk(m, x, logits_local, local_ids)
    if ticket is not None:
        ticket.wait()
    else:
        q = _gather(q_local)
    # The old swizzled local scale array is padded to 128 rows per
    # rank. For uneven counts, transport linear scales and swizzle exactly
    # once with the same global M as the BF16 gather + quantize path.
    # Join the scale bytes with the two tiny routing packets.
    sw = sf_local.view(torch.uint8).view(rows, 160)
    w0 = local_topk.topk_weights.contiguous()
    i0 = local_topk.topk_ids.contiguous()
    assert w0.shape[0] == i0.shape[0] == rows
    packet = _gather(torch.cat((sw, w0.view(torch.uint8), i0.view(torch.uint8)), dim=-1))
    m0 = 160 + w0.element_size() * w0.shape[-1]
    sf = block_scale_interleave(packet[:, :160].contiguous())
    weights = packet[:, 160:m0].contiguous().view(w0.dtype)
    ids = packet[:, m0:].contiguous().view(i0.dtype)
    topk = StandardTopKOutput(weights, ids, None)
    _overlap = _SHARED_OVERLAP and q.is_cuda and not torch.cuda.is_current_stream_capturing()
    with get_forward().scoped(mlp_reduce_scatter=True):
        dispatch = StandardDispatchOutput(hidden_states=q, hidden_states_scale=sf, topk_output=topk)
        if _overlap:
            # Both experts read the same immutable input. Join the side
            # stream before reducing their outputs.
            _ev_in = torch.cuda.Event()
            _ev_in.record()
            _s = _overlap_stream()
            _s.wait_event(_ev_in)
            with torch.cuda.stream(_s):
                shared = m._forward_shared_experts(q, pre_quant_input=Mxfp8SwizzledInput(q, sf))
                _ev_out = torch.cuda.Event()
                _ev_out.record(_s)
            routed = m.experts.quant_method.apply(m.experts, dispatch).hidden_states
            torch.cuda.current_stream().wait_event(_ev_out)
            shared.record_stream(torch.cuda.current_stream())
        else:
            routed = m.experts.quant_method.apply(m.experts, dispatch).hidden_states
            shared = m._forward_shared_experts(q, pre_quant_input=Mxfp8SwizzledInput(q, sf))
        from sglang.srt import dsv41_transfer

        trial = None
        if terminal is None and dsv41_transfer.MODE:
            trial = dsv41_transfer.attempt(m, layer.layer_id, routed, shared, parallel.attn_cp_group)
        if trial is not None and dsv41_transfer.MODE == 2:
            out = trial
        else:
            out = maybe_fuse_routed_scale_and_shared_add(m.experts, routed, shared, m.routed_scaling_factor)
            if terminal is not None and terminal.mode == 3:
                # Keep the original reduce_scatter shape for shape-sensitive
                # transports. All ranks have the same live offsets for this case.
                y = out.new_zeros(8, gate_rows, 5120)
                y.index_copy_(1, terminal.take, out.view(8, rows, 5120))
                out = y.view(-1, 5120)
            out = _reduce(out)
            if trial is not None:
                dsv41_transfer.check(trial, out)
        if terminal is not None:
            if terminal.mode == 3:
                return out
            return out.new_zeros(gate_rows, 5120).index_copy_(0, terminal.take, out)

    key = (layer.layer_id, rows >= 1024, rows % 16 == 0, rows % 128 == 0, _PIPE)
    if not torch.cuda.is_current_stream_capturing() and (_EXTEND == 2 or key not in _SEEN):
        _SEEN.add(key)
        event = dict(
            kind="engaged",
            code_version=3,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            local_rows=x.shape[0],
            hidden=x.shape[1],
            global_rows=q.shape[0],
            payload_bytes=q.numel(),
            scale_bytes=sf.numel(),
            logits_bytes=0,
            routing_bytes=(weights.numel() * weights.element_size() + ids.numel() * ids.element_size()),
            router_shape="native_global_M_sparse_rows",
            shared_quant=type(m.shared_experts.gate_up_proj.quant_method).__name__,
            shared_tp1=m._shared_expert_tp1,
            shared_overlap=_overlap,
            expert_quant=type(m.experts.quant_method).__name__,
        )
        event.update(pipeline=bool(_PIPE), regular=rows % 128 == 0)
        if _EXTEND or _PIPE:
            token = _NATIVE.set(True)
            try:
                full = _gather(x)
                rq, rs = mxfp8_quantize(full, is_sf_swizzled_layout=True, alignment=32)
                reference_logits = m.gate(full)
                logits = _gather(logits_local)  # qualification only
                rt = _topk(m, full, reference_logits, input_ids_global)
                checks = dict(
                    payload_equal=torch.equal(q.view(torch.uint8), rq.view(torch.uint8)),
                    scale_equal=torch.equal(sf.view(-1), rs.view(-1)),
                    router_equal=torch.equal(logits, reference_logits),
                    topk_ids_equal=torch.equal(topk.topk_ids, rt.topk_ids),
                    topk_weights_equal=torch.equal(topk.topk_weights, rt.topk_weights),
                )
                saved = out.clone()
                from sglang.srt.models.deepseek_common.moe_transport import _every_row_routed

                with _every_row_routed(batch, full.shape[0]):
                    raw = m(
                        full,
                        batch,
                        input_ids=input_ids,
                        input_ids_global=input_ids_global,
                        skip_shared_experts=False,
                        return_moe_output=False,
                        leave_output_sum=True,
                    )
                from sglang.srt.models.deepseek_v2 import MoEOutput

                ref = _reduce(raw.get_merged() if isinstance(raw, MoEOutput) else raw)
                diff = saved.float() - ref.float()
                event.update(
                    checks,
                    output_equal=torch.equal(saved, ref),
                    max_abs=float(diff.abs().max()),
                    relative_l2=float(diff.norm() / ref.float().norm().clamp_min(1e-30)),
                )
                # Never diverge collective sequences on different ranks.
                import torch.distributed as dist
                from sglang.srt.distributed import get_tp_group

                flag = torch.tensor(
                    int(all(checks.values()) and event["output_equal"]), device=x.device, dtype=torch.int32
                )
                dist.all_reduce(flag, group=get_tp_group().device_group, op=dist.ReduceOp.MIN)
                event["all_match"] = bool(flag.item())
                _record(layer, event)
                if not event["all_match"]:
                    _DISABLED = True
                # For the shadow batches, downstream layers consume the native answer.
                return ref
            finally:
                _NATIVE.reset(token)
        else:
            _record(layer, event)
    return out
