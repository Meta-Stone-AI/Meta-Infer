"""DeepSeek V4.1 CP8 on SM120. Keep the model's CUDA residual boundary intact.

The input is an equal, padded, rank-major shard. Each local gate runs at
the global GEMM shape before gathering routes. Only full 128-row MXFP8
scale tiles can be concatenated without reordering.
"""

import logging
import os

import torch

log = logging.getLogger(__name__)
_reported = set()


def _report(reason):
    if reason not in _reported:
        _reported.add(reason)
        log.info("DSV41 CP MXFP8 %s", reason)


def eligible(moe, x):
    """Choose the wire format before any rank enters a collective."""
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
    from sglang.srt.layers.quantization.mxfp8_input import accepts_mxfp8_swizzled_input
    from sglang.srt.runtime_context import get_parallel

    if os.environ.get("METAINFER_DSV41_ENABLE_CP_MXFP8") != "1":
        raise RuntimeError("DeepSeek CP8 requested without the MXFP8 policy")
    p = get_parallel()
    if (p.tp_size, p.attn_cp_size, p.attn_tp_size, p.attn_dp_size, p.moe_ep_size) != (8, 8, 1, 1, 4):
        raise RuntimeError("unexpected DeepSeek parallel groups")
    if moe.is_nextn or not x.shape[0] or x.shape[0] % 128:
        _report("native path for draft or incomplete tile")
        return False
    if x.ndim != 2 or x.shape[1] != 5120 or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise RuntimeError("unexpected DeepSeek CP activation")
    experts = moe.experts
    method = experts.quant_method
    shared = moe.shared_experts
    if not (
        type(method).__name__ == "Mxfp4FlashinferCutlassMoEMethod"
        and method._use_mxfp8_act_scaling
        and isinstance(experts.dispatcher, StandardDispatcher)
        and not experts.moe_runner_config.apply_router_weight_on_input
        and not moe._enable_a2a_moe
        and not moe._fuse_shared_experts_inside_sbo
        and not moe.num_fused_shared_experts
        and not moe._shared_expert_tp1
        and shared is not None
        and accepts_mxfp8_swizzled_input(shared.gate_up_proj)
        and shared.gate_up_proj.quant_method.mxfp8_dense_backend.is_flashinfer_cutlass()
    ):
        raise RuntimeError("DeepSeek CP8 expects shared MXFP8 and routed MXFP4 CUTLASS experts")
    return True


def _gather(local, size):
    from sglang.srt.layers.dp_attention import attn_cp_all_gather_into_tensor

    local = local.contiguous()
    out = local.new_empty((size * local.shape[0], *local.shape[1:]))
    attn_cp_all_gather_into_tensor(out.view(torch.uint8), local.view(torch.uint8))
    return out


def forward(moe, x, input_ids_global):
    """Return unreduced outputs to MoeTransport, which owns the row reduction."""
    from flashinfer import mxfp8_quantize
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
    from sglang.srt.models.deepseek_v2 import MoEOutput
    from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    size, rows = p.attn_cp_size, x.shape[0]
    start = p.attn_cp_rank * rows
    span = slice(start, start + rows)
    if input_ids_global is not None and input_ids_global.shape[0] != rows * size:
        raise ValueError("DeepSeek CP token IDs must match gathered rows")
    local_ids = input_ids_global[span] if input_ids_global is not None else None
    # Preserve gate GEMM shape and global row positions, including padding.
    padded = x.new_zeros((rows * size, x.shape[1]))
    padded[span].copy_(x)
    logits = moe.gate(padded)[span].contiguous()
    del padded
    if not moe.is_hash and moe.gate.e_score_correction_bias_vl is not None:
        routes = vision_topk(moe, logits, local_ids)
    else:
        kwargs = {"input_ids": local_ids} if moe.is_hash else {}
        routes = moe.topk(x, logits, **kwargs)
    quant, scales = mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32)
    data = _gather(quant, size)
    scales = _gather(scales.view(torch.uint8).reshape(-1), size)
    topk = StandardTopKOutput(_gather(routes.topk_weights, size), _gather(routes.topk_ids, size), None)
    dispatch = StandardDispatchOutput(data, scales, topk)
    routed = moe.experts.quant_method.apply(moe.experts, dispatch).hidden_states
    shared = moe._forward_shared_experts(data, pre_quant_input=Mxfp8SwizzledInput(data, scales))
    _report("engaged")
    return MoEOutput(routed, shared, moe.experts, moe.routed_scaling_factor, False)
