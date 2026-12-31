"""CP8 native MXFP8 transport for the SM120 DeepSeek MXFP4 expert path.

Only full, regular CP blocks engage. Router consumes the original local BF16;
shared and routed experts reuse the exact native MXFP8 input. Decode, ragged
tails, unsupported dispatch/configuration and reference audits use native code.
"""
import contextlib
import contextvars
import hashlib
import json
import os
import time
from pathlib import Path

import torch

_NATIVE = contextvars.ContextVar("metainfer_cp_mxfp8_native", default=False)
_ENABLED = os.getenv("METAINFER_DSV41_ENABLE_CP_MXFP8", "0") == "1"
_AUDIT = os.getenv("METAINFER_DSV41_ENABLE_CP_MXFP8_AUDIT", "0") == "1"
_SHARED_OVERLAP = os.getenv("METAINFER_DSV41_ENABLE_SHARED_EXPERT_OVERLAP", "0") == "1"
# Reuse a stream so the caching allocator can keep its per-stream pool
# across layers and avoid repeated cross-stream synchronization.
_OVERLAP_STREAM = None


def _overlap_stream():
    global _OVERLAP_STREAM
    if _OVERLAP_STREAM is None:
        _OVERLAP_STREAM = torch.cuda.Stream()
    return _OVERLAP_STREAM
_SEEN = set()

def enabled():
    return _ENABLED and not _NATIVE.get()

def eligible(layer, x):
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_parallel
    m = layer.mlp
    p = get_parallel()
    if not (enabled() and get_moe_a2a_backend().is_none()
            and p.attn_cp_size == 8 and p.attn_tp_size == 1
            and p.attn_dp_size == 1 and p.tp_size == 8
            and p.moe_ep_size == 4 and not m.is_nextn
            and x.dtype == torch.bfloat16 and x.ndim == 2
            and x.shape[1] == 5120 and x.shape[0] >= 128
            and x.shape[0] % 128 == 0):
        return False
    e = m.experts
    qm = getattr(e, "quant_method", None)
    s = getattr(m, "shared_experts", None)
    sq = getattr(getattr(s, "gate_up_proj", None), "quant_method", None)
    return (type(qm).__name__ == "Mxfp4FlashinferCutlassMoEMethod"
            and bool(getattr(qm, "_use_mxfp8_act_scaling", False))
            and isinstance(e.dispatcher, StandardDispatcher)
            and not e.moe_runner_config.apply_router_weight_on_input
            and not m._enable_a2a_moe and not m._fuse_shared_experts_inside_sbo
            and m.num_fused_shared_experts == 0
            and not m._shared_expert_tp1 and s is not None
            and sq is not None
            and (getattr(sq, "use_mxfp8", False)
                 or getattr(s.gate_up_proj, "block_fp8_mxfp8_ready", False))
            and getattr(sq, "mxfp8_dense_backend", None) is not None
            and sq.mxfp8_dense_backend.is_flashinfer_cutlass())

def _record(layer, event):
    from sglang.srt.runtime_context import get_parallel
    folder = Path(os.environ["METAINFER_DSV41_CP_MXFP8_LOG_DIR"])
    folder.mkdir(parents=True, exist_ok=True)
    rank = get_parallel().attn_cp_rank
    with (folder / f"rank{rank}.jsonl").open("a") as f:
        f.write(json.dumps(dict(layer=layer.layer_id, rank=rank,
                               epoch=time.time(), **event)) + "\n")

def _gather(x):
    from sglang.srt.layers.dp_attention import attn_cp_all_gather_into_tensor
    from sglang.srt.runtime_context import get_parallel
    out = torch.empty((x.shape[0] * get_parallel().attn_cp_size, *x.shape[1:]),
                      dtype=x.dtype, device=x.device)
    # NCCL transports native FP8 payload/scales as bytes.
    inp = x.view(torch.uint8) if x.dtype == torch.float8_e4m3fn else x
    dst = out.view(torch.uint8) if x.dtype == torch.float8_e4m3fn else out
    attn_cp_all_gather_into_tensor(dst, inp)
    return out

def _topk(m, hidden, logits, input_ids_global):
    if m.gate.e_score_correction_bias_vl is not None:
        from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
        return vision_topk(m, logits, input_ids_global, num_token_non_padded=None)
    kw = {"input_ids": input_ids_global} if m.is_hash else {}
    return m.topk(hidden, logits, num_token_non_padded=None, **kw)

def run(layer, x, batch, input_ids, input_ids_global):
    from flashinfer import mxfp8_quantize
    from sglang.srt.layers.communicator_dsa_cp import dsa_cp_reduce_scatter_hidden_states
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.models.deepseek_v2 import maybe_fuse_routed_scale_and_shared_add
    from sglang.srt.runtime_context import get_forward
    m = layer.mlp
    q_local, sf_local = mxfp8_quantize(
        x, is_sf_swizzled_layout=True, alignment=32)
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    parallel = get_parallel()
    rows = x.shape[0]
    lo = parallel.attn_cp_rank * rows
    padded = torch.zeros((rows * parallel.attn_cp_size, x.shape[1]),
                         dtype=x.dtype, device=x.device)
    padded[lo:lo + rows].copy_(x)
    # Retain native global-M GEMM shape and the original row indices. Changing
    # M to local rows changes cuBLAS accumulation and can flip near-tied top-k.
    logits_local = m.gate(padded)[lo:lo + rows].contiguous()
    del padded
    local_ids = (input_ids_global[lo:lo + rows].contiguous()
                 if input_ids_global is not None else None)
    local_topk = _topk(m, x, logits_local, local_ids)
    q = _gather(q_local)
    sf = _gather(sf_local.view(-1))
    weights = _gather(local_topk.topk_weights.contiguous())
    ids = _gather(local_topk.topk_ids.contiguous())
    topk = StandardTopKOutput(weights, ids, None)
    _overlap = (_SHARED_OVERLAP and q.is_cuda
                and not torch.cuda.is_current_stream_capturing())
    with get_forward().scoped(mlp_reduce_scatter=True):
        dispatch = StandardDispatchOutput(
            hidden_states=q, hidden_states_scale=sf, topk_output=topk)
        if _overlap:
            # Shared-expert overlap by mas follows the DeepInfer dataflow.
            # Both experts read the gathered quantized input. The side stream
            # waits for the input event, and the combine waits for both outputs.
            # The serial path is used during graph capture.
            _ev_in = torch.cuda.Event()
            _ev_in.record()
            _s = _overlap_stream()
            _s.wait_event(_ev_in)
            with torch.cuda.stream(_s):
                shared = m._forward_shared_experts(q, pre_quant_input=(q, sf))
                _ev_out = torch.cuda.Event()
                _ev_out.record(_s)
            routed = m.experts.quant_method.apply(m.experts, dispatch).hidden_states
            torch.cuda.current_stream().wait_event(_ev_out)
            shared.record_stream(torch.cuda.current_stream())
        else:
            routed = m.experts.quant_method.apply(m.experts, dispatch).hidden_states
            shared = m._forward_shared_experts(q, pre_quant_input=(q, sf))
        out = maybe_fuse_routed_scale_and_shared_add(
            m.experts, routed, shared, m.routed_scaling_factor)
        out = dsa_cp_reduce_scatter_hidden_states(out)

    key = layer.layer_id
    if key not in _SEEN:
        _SEEN.add(key)
        event = dict(kind="engaged", code_version=3, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), local_rows=x.shape[0], hidden=x.shape[1],
                     global_rows=q.shape[0], payload_bytes=q.numel(),
                     scale_bytes=sf.numel(), logits_bytes=0, routing_bytes=(weights.numel()*weights.element_size()+ids.numel()*ids.element_size()), router_shape="native_global_M_sparse_rows",
                     shared_quant=type(m.shared_experts.gate_up_proj.quant_method).__name__,
                     shared_tp1=m._shared_expert_tp1,
                     shared_overlap=_overlap,
                     expert_quant=type(m.experts.quant_method).__name__)
        if _AUDIT:
            token = _NATIVE.set(True)
            try:
                from sglang.srt.layers.communicator_dsa_cp import dsa_cp_gather_hidden_states
                full = dsa_cp_gather_hidden_states(x)
                rq, rs = mxfp8_quantize(full, is_sf_swizzled_layout=True, alignment=32)
                reference_logits = m.gate(full)
                logits = _gather(logits_local)  # qualification only
                rt = _topk(m, full, reference_logits, input_ids_global)
                checks = dict(payload_equal=torch.equal(q.view(torch.uint8), rq.view(torch.uint8)),
                              scale_equal=torch.equal(sf.view(-1), rs.view(-1)),
                              router_equal=torch.equal(logits, reference_logits),
                              topk_ids_equal=torch.equal(topk.topk_ids, rt.topk_ids),
                              topk_weights_equal=torch.equal(topk.topk_weights, rt.topk_weights))
                saved = out.clone()
                ref = layer._run_moe_ffn_dp_sync(x, batch, input_ids=input_ids,
                                               input_ids_global=input_ids_global)
                diff = (saved.float() - ref.float())
                event.update(checks, output_equal=torch.equal(saved, ref),
                             max_abs=float(diff.abs().max()),
                             relative_l2=float(diff.norm()/ref.float().norm().clamp_min(1e-30)))
                _record(layer, event)
                assert all(checks.values()), event
                # The candidate introduces no activation quantization beyond native.
                # Any full-layer mismatch is treated as a qualification failure.
                assert event["output_equal"], event
            finally:
                _NATIVE.reset(token)
        else:
            _record(layer, event)
    return out

_DIAG_SEEN=set()
def diagnose(layer,x):
    from sglang.srt.runtime_context import get_parallel
    p=get_parallel();m=layer.mlp;e=m.experts
    qm=e.quant_method;s=getattr(m,"shared_experts",None)
    sq=getattr(getattr(s,"gate_up_proj",None),"quant_method",None)
    key=(layer.layer_id,x.shape[0]>=128)
    if key in _DIAG_SEEN:return
    _DIAG_SEEN.add(key)
    data=dict(kind="diagnostic",layer=layer.layer_id,rank=p.attn_cp_rank,
        rows=x.shape[0],hidden=x.shape[-1],dtype=str(x.dtype),
        cp=p.attn_cp_size,attn_tp=p.attn_tp_size,attn_dp=p.attn_dp_size,tp=p.tp_size,ep=p.moe_ep_size,
        is_nextn=m.is_nextn,expert_quant=type(qm).__name__,
        expert_mxfp8=getattr(qm,"_use_mxfp8_act_scaling",None),
        expert_fi_kernel=getattr(qm,"_fi_kernel",None),
        expert_backend=getattr(e,"_mxfp4_backend",None),
        dispatcher=type(e.dispatcher).__name__,
        apply_router_weight=e.moe_runner_config.apply_router_weight_on_input,
        a2a=m._enable_a2a_moe,sbo=m._fuse_shared_experts_inside_sbo,
        fused_shared=m.num_fused_shared_experts,shared_tp1=m._shared_expert_tp1,
        shared_quant=type(sq).__name__,shared_use_mxfp8=getattr(sq,"use_mxfp8",None),
        shared_block_as_mxfp8=getattr(sq,"block_fp8_as_mxfp8",None),
        shared_block_ready=getattr(getattr(s,"gate_up_proj",None),"block_fp8_mxfp8_ready",None),
        shared_dense_backend=str(getattr(sq,"mxfp8_dense_backend",None)),
        vision_bias=m.gate.e_score_correction_bias_vl is not None)
    folder=Path(os.environ["METAINFER_DSV41_CP_MXFP8_LOG_DIR"]);folder.mkdir(parents=True,exist_ok=True)
    with (folder/f"diagnostic-rank{p.attn_cp_rank}.jsonl").open("a") as f:f.write(json.dumps(data)+"\n")
