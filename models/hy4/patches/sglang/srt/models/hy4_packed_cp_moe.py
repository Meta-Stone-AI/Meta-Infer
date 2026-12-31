"""Experimental formal Hy4 FP8-routed/BF16-shared CP4 Prefill for full 4K chunks."""
import logging

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.runtime_context import get_parallel


def eligible(mlp, local):
    p = get_parallel()
    e = mlp.experts
    return (
        local.dtype == torch.bfloat16 and tuple(local.shape) == (1024, 6144)
        and p.attn_cp_size == p.tp_size == 4 and mlp.moe_ep_size == 1
        and not mlp.is_hash and mlp.gate.e_score_correction_bias_vl is None
        and e.runner_backend is not None and e.runner_backend.is_triton()
        and not mlp.routed_scaling_factor_fused_in_topk
        and not mlp.reduce_results and not e.reduce_results
        and e.w13_weight.dtype == torch.float8_e4m3fn
        and tuple(e.w13_weight.shape) == (256, 1024, 6144)
        and tuple(e.w13_weight_scale.shape) == (256, 8, 48)
        and tuple(e.w2_weight_scale.shape) == (256, 48, 4)
        and not e.moe_runner_config.no_combine
    )


def gather_weight(tensor, group):
    shape = (group.size(), *tensor.shape)
    result = tensor.new_empty(shape)
    dist.all_gather_into_tensor(result.flatten(0, 1), tensor.contiguous(), group=group)
    return result


def shared_weights(mlp, group):
    cached = getattr(mlp, "_hy4_packed_cp_weights", None)
    if cached is None:
        tp = get_parallel().tp_group.device_group
        assert dist.get_process_group_ranks(tp) == dist.get_process_group_ranks(group)
        shared = mlp.shared_experts
        gu = gather_weight(shared.gate_up_proj.weight, group)
        # Each rank owns [gate_shard, up_shard]; the activation expects [all_gate, all_up].
        gate, up = gu.chunk(2, dim=1)
        gu_full = torch.cat((gate.flatten(0, 1), up.flatten(0, 1)))
        down = gather_weight(shared.down_proj.weight, group).transpose(0, 1).flatten(1)
        cached = (gu_full, down)
        mlp._hy4_packed_cp_weights = cached
        logging.getLogger(__name__).info("Hy4 packed CP4 MoE active, layer=%d", mlp.layer_id)
    return cached


def packed_forward(mlp, local, *, overlap_shared=False):
    group = get_parallel().attn_cp_group.device_group
    gate_up, down = shared_weights(mlp, group)
    quant, scales = sglang_per_token_group_quant_fp8(local, 128)
    topk = mlp.topk(local, mlp.gate(local))
    assert isinstance(topk, StandardTopKOutput)
    assert topk.topk_weights.dtype == torch.float32 and topk.topk_ids.dtype == torch.int32
    packet = torch.cat([v.contiguous().view(torch.uint8) for v in
                        (quant, scales, topk.topk_weights, topk.topk_ids)], dim=1)
    rows = local.size(0) * group.size()
    full = packet.new_empty((rows, packet.size(1)))
    transfer = dist.all_gather_into_tensor(full, packet, group=group, async_op=overlap_shared)
    local_shared = F.linear(mlp.shared_experts.act_fn(F.linear(local, gate_up)), down)
    if overlap_shared:
        transfer.wait()
    aq, scale, weight, ids = full.split((6144, 192, 32, 32), dim=1)
    e = mlp.experts
    metadata = StandardTopKOutput(weight.contiguous().view(torch.float32),
                                  ids.contiguous().view(torch.int32), None)
    # Prequantized native Triton uses this buffer for the output shape/dtype and
    # may overwrite it in inplace mode. The first expert GEMM reads aq and scale.
    workspace = local.new_empty((rows, local.size(1)))
    routed = fused_experts(workspace, e.w13_weight, e.w2_weight, metadata,
                           e.moe_runner_config, use_fp8_w8a8=True, block_shape=[128, 128],
                           w1_scale=e.w13_weight_scale, w2_scale=e.w2_weight_scale,
                           a1_q=aq.contiguous().view(torch.float8_e4m3fn),
                           a1_scale=scale.contiguous().view(torch.float32))
    # The unmodified FFN boundary still owns the cross-rank sum and residual.
    # Exactly one rank supplies the complete shared contribution for each row.
    routed.narrow(0, group.rank() * local.size(0), local.size(0)).add_(local_shared)
    return routed
