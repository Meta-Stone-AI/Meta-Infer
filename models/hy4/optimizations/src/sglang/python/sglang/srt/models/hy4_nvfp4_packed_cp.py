"""Send packed FP4 activations and router outputs over the 4-rank Prefill gather."""

import logging

from flashinfer import nvfp4_block_scale_interleave
from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
    FlashInferCutlassMoeQuantInfo,
    fused_experts_none_to_flashinfer_cutlass,
)
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.fp4_utils import fp4_quantize
from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
    maybe_fuse_routed_scale_and_shared_add,
)
from sglang.srt.models.hy4_packed_cp_moe import shared_weights
from sglang.srt.runtime_context import get_parallel
import torch
import torch.distributed as dist
import torch.nn.functional as F


def eligible(mlp, local):
    parallel = get_parallel()
    experts = mlp.experts
    ep_size = mlp.moe_ep_size
    if not (
        local.dtype == torch.bfloat16
        and local.shape[1] == 6144
        and 256 <= local.shape[0] <= 2048
        and local.shape[0] % 128 == 0
        and parallel.attn_cp_size == parallel.tp_size == 4
        and ep_size in (1, 4)
        and not mlp.is_hash
        and mlp.gate.e_score_correction_bias_vl is None
        and not mlp.reduce_results
        and not experts.reduce_results
        and not mlp._shared_expert_tp1
        and experts.runner_backend is not None
        and experts.runner_backend.is_flashinfer_cutlass()
        and not experts.moe_runner_config.apply_router_weight_on_input
        and not experts.moe_runner_config.no_combine
        and tuple(experts.w13_weight.shape) == (256 // ep_size, 1024 * ep_size, 3072)
        and experts.w13_weight.dtype == torch.uint8
        and tuple(experts.w2_weight.shape) == (256 // ep_size, 6144, 256 * ep_size)
    ):
        return False
    verified = getattr(experts, "_hy4_cp_shared_activation_scale", None)
    if verified is None:
        scale = experts.w13_input_scale_quant
        verified = torch.equal(scale, scale[0].expand_as(scale))
        experts._hy4_cp_shared_activation_scale = verified
        if verified:
            logging.getLogger(__name__).info(
                "Hy4 NVFP4 packed CP active, layer=%d", mlp.layer_id
            )
    return verified


def packed_forward(mlp, local):
    group = get_parallel().attn_cp_group.device_group
    experts = mlp.experts
    gate_up, down = shared_weights(mlp, group)
    quant, scales = fp4_quantize(
        local, experts.w13_input_scale_quant[:1], is_sf_swizzled_layout=False
    )
    topk = mlp.topk(local, mlp.gate(local))
    if not isinstance(topk, StandardTopKOutput):
        raise ValueError("Hy4 NVFP4 packed CP requires standard TopK output")
    weights = topk.topk_weights.to(torch.float32)
    ids = topk.topk_ids.to(torch.int32)
    packet = torch.cat(
        [
            item.contiguous().view(torch.uint8).reshape(local.size(0), -1)
            for item in (quant, scales, weights, ids)
        ],
        dim=1,
    )
    full = packet.new_empty((local.size(0) * group.size(), packet.size(1)))
    transfer = dist.all_gather_into_tensor(full, packet, group=group, async_op=True)
    local_shared = F.linear(mlp.shared_experts.act_fn(F.linear(local, gate_up)), down)
    transfer.wait()
    x, scales, weights, ids = full.split((3072, 384, 32, 32), dim=1)
    x = x.contiguous()
    scales = nvfp4_block_scale_interleave(scales.contiguous())
    weights = weights.contiguous().view(torch.float32)
    ids = ids.contiguous().view(torch.int32)
    dispatched = StandardDispatchOutput(
        hidden_states=x,
        hidden_states_scale=scales,
        topk_output=StandardTopKOutput(weights, ids, None),
    )
    alpha, beta, limit = experts._cutlass_swiglu_params
    quant_info = FlashInferCutlassMoeQuantInfo(
        quant_type="fp4",
        w13_weight=experts.w13_weight,
        w2_weight=experts.w2_weight,
        output_dtype=local.dtype,
        quant_scales=[
            experts.w13_input_scale_quant,
            experts.w13_weight_scale,
            experts.g1_alphas,
            experts.w2_input_scale_quant,
            experts.w2_weight_scale,
            experts.g2_alphas,
        ],
        swiglu_alpha=alpha,
        swiglu_beta=beta,
        swiglu_limit=limit,
        apply_routed_scaling_factor=False,
    )
    routed = fused_experts_none_to_flashinfer_cutlass(
        dispatched, quant_info, experts.moe_runner_config
    ).hidden_states
    routed = maybe_fuse_routed_scale_and_shared_add(
        experts, routed, None, mlp.routed_scaling_factor
    )
    # The unchanged FFN boundary owns the cross-rank sum and residual.
    routed.narrow(0, group.rank() * local.size(0), local.size(0)).add_(local_shared)
    return routed
