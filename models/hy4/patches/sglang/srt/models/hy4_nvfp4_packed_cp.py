"""Send packed FP4 activations and router outputs over the 4-rank Prefill gather."""

import logging
import os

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
from sglang.srt.models.hy4_prefill_alignment import ARM, shared_forward
from sglang.srt.runtime_context import get_parallel
import torch
import torch.distributed as dist
import triton
import triton.language as tl


PACKET_WIDTH = 3520
ACTIVATION_WIDTH = 3072
SCALE_WIDTH = 384
EXPERTS_PER_TOKEN = 8
_LOCAL_CP_GRAPH = os.environ.get("METAINFER_HY4_ENABLE_PREFILL_LOCAL_CP_GRAPH") == "1"


@triton.jit
def _unpack(
    packet, activation, scale, weight, expert_id, rows: tl.constexpr,
    activation_programs: tl.constexpr, block: tl.constexpr,
):
    program = tl.program_id(0)
    lane = tl.arange(0, block)
    if program < activation_programs:
        offset = program * block + lane
        row = offset // 3072
        col = offset % 3072
        valid = row < rows
        value = tl.load(packet + row * 3520 + col, valid, 0)
        tl.store(activation + offset, value, valid)
    else:
        offset = (program - activation_programs) * block + lane
        row = offset // 512
        col = offset % 512
        valid = (row < rows) & (col < 448)
        value = tl.load(packet + row * 3520 + 3072 + col, valid, 0)
        # FlashInfer interleaves each 128x4 tile as [inner row, row group, scale].
        swizzled = (row // 128 * 96 + col // 4) * 512
        swizzled += (row % 32) * 16 + (row % 128 // 32) * 4 + col % 4
        tl.store(scale + swizzled, value, valid & (col < 384))
        tl.store(weight + row * 32 + col - 384, value, valid & (col >= 384) & (col < 416))
        tl.store(expert_id + row * 32 + col - 416, value, valid & (col >= 416))


def unpack_nvfp4_packet(packet):
    """Return packed activations, interleaved FP4 scales, weights and expert IDs."""
    rows, width = packet.shape
    if (width != PACKET_WIDTH or rows == 0 or rows % 128
            or packet.dtype != torch.uint8 or not packet.is_cuda or not packet.is_contiguous()):
        raise ValueError("Expected a contiguous Hy4 CUDA byte packet with 128-row alignment")
    activation = packet.new_empty((rows, ACTIVATION_WIDTH))
    scale = packet.new_empty(rows * SCALE_WIDTH)
    weight = packet.new_empty((rows, EXPERTS_PER_TOKEN), dtype=torch.float32)
    expert_id = packet.new_empty((rows, EXPERTS_PER_TOKEN), dtype=torch.int32)
    block = 2048
    activation_programs = triton.cdiv(rows * ACTIVATION_WIDTH, block)
    grid = (activation_programs + triton.cdiv(rows * 512, block),)
    _unpack[grid](
        packet, activation, scale, weight.view(torch.uint8), expert_id.view(torch.uint8),
        rows, activation_programs, block,
    )
    return activation, scale, weight, expert_id


def eligible(mlp, local):
    parallel = get_parallel()
    experts = mlp.experts
    ep_size = mlp.moe_ep_size
    if not (
        local.dtype == torch.bfloat16
        and local.shape[1] == 6144
        and 256 <= local.shape[0] <= 2048
        # The gathered tensor needs 128-row scale tiles. Unswizzled
        # quantization and per-row metadata operate on each local CP shard.
        and local.shape[0] * 4 % 128 == 0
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


def _prepare_packet(mlp, local, *, word_pack=False):
    experts = mlp.experts
    quant, scales = fp4_quantize(
        local, experts.w13_input_scale_quant[:1], is_sf_swizzled_layout=False
    )
    topk = mlp.topk(local, mlp.gate(local))
    if not isinstance(topk, StandardTopKOutput):
        raise ValueError("Hy4 NVFP4 packed CP requires standard TopK output")
    weights = topk.topk_weights.to(torch.float32)
    ids = topk.topk_ids.to(torch.int32)
    if word_pack:
        from sglang.srt.models.hy4_cp_packet_words import pack

        return pack(quant.contiguous(), scales.contiguous(), weights.contiguous(), ids.contiguous())
    return torch.cat(
        [
            item.contiguous().view(torch.uint8).reshape(local.size(0), -1)
            for item in (quant, scales, weights, ids)
        ],
        dim=1,
    )


def _packet_for_forward(mlp, local):
    if not (
        _LOCAL_CP_GRAPH
        and local.shape == (896, 6144)
        and local.is_contiguous()
        and not torch.cuda.is_current_stream_capturing()
    ):
        return _prepare_packet(mlp, local)

    stream = torch.cuda.current_stream(local.device)
    cached = getattr(mlp, "_hy4_local_cp_graph", None)
    if cached is None:
        # The NCCL transfer and shared expert remain outside the captured region.
        reference = _prepare_packet(mlp, local)
        static_input = local.clone()
        _prepare_packet(mlp, static_input, word_pack=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            packet = _prepare_packet(mlp, static_input, word_pack=True)
        graph.replay()
        if not torch.equal(reference, packet):
            mlp._hy4_local_cp_graph = False
            logging.getLogger(__name__).warning(
                "HY4 local CP packet graph mismatch, layer=%d", mlp.layer_id
            )
            return reference
        mlp._hy4_local_cp_graph = (graph, static_input, packet, stream)
        logging.getLogger(__name__).info(
            "HY4 local CP packet graph active, layer=%d rows=896", mlp.layer_id
        )
        return packet

    if cached is False or cached[3] != stream:
        return _prepare_packet(mlp, local)
    graph, static_input, packet, _ = cached
    static_input.copy_(local)
    graph.replay()
    return packet


def packed_forward(mlp, local):
    group = get_parallel().attn_cp_group.device_group
    experts = mlp.experts
    gate_up, down = shared_weights(mlp, group)
    local_rows = local.size(0)
    if local_rows % 128 and not getattr(mlp, "_hy4_packed_tail_logged", False):
        logging.getLogger(__name__).info(
            "HY4 Prefill packed CP tail active, layer=%d local_rows=%d", mlp.layer_id, local_rows
        )
        mlp._hy4_packed_tail_logged = True
    packet = _packet_for_forward(mlp, local)
    full = packet.new_empty((local.size(0) * group.size(), packet.size(1)))
    transfer = dist.all_gather_into_tensor(full, packet, group=group, async_op=True)
    defer_shared = 'shared-rs' in ARM.get()
    if not defer_shared:
        local_shared = shared_forward(mlp, local, gate_up, down)
    transfer.wait()
    if os.getenv("METAINFER_HY4_ENABLE_PREFILL_FUSED_CP_UNPACK") == "1":
        x, scales, weights, ids = unpack_nvfp4_packet(full)
    else:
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
    if defer_shared:
        routed._hy4_shared_for_rs = (mlp, local, gate_up, down)
    else:
        routed.narrow(0, group.rank() * local.size(0), local.size(0)).add_(local_shared)
    return routed
