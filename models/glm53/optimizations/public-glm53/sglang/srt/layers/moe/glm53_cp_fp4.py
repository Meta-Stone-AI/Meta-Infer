"""Opt-in GLM53 CP4 MoE transport: quantize before all-gather.

Source idea: DeepInfer 5537415, v4_modules/mlp.py (quantized dispatch).
The wire layout follows SGLang StandardDispatcher's existing NVFP4 path.
This SM120 experiment keeps the ordinary CUTLASS kernels and BF16 reduction.
"""
import logging
import os

logger = logging.getLogger(__name__)
_FLAG = "METAINFER_GLM53_ENABLE_CP_FP4_ALL_GATHER"
_SHARED_OVERLAP_FLAG = "METAINFER_GLM53_ENABLE_CP_FP4_SHARED_EXPERT_OVERLAP"
_PCIE_RS_FLAG = "METAINFER_GLM53_ENABLE_CP_FP4_PCIE_REDUCE_SCATTER"
# One slab per device communicator, owned until worker exit. Never per layer.
_PCIE_RS_WORKSPACES = {}


def validate_settings(settings):
    tp, cp = settings.get("tp"), settings.get("cp")
    if tp != 4:
        raise ValueError(f"{_FLAG} requires tp=4, got {tp!r}")
    if cp != tp:
        raise ValueError(f"{_FLAG} requires cp=tp={tp}, got cp={cp!r}")
    ep = settings.get("ep")
    if ep != 1 and not (
        tp == cp == ep == 4 and settings.get("moe_tp") == 1
    ):
        raise ValueError(
            f"{_FLAG} requires ep=1 or TP4/CP4/EP4 with moe_tp=1; "
            f"got ep={ep!r}, moe_tp={settings.get('moe_tp')!r}"
        )
    expected = dict(model_type="glm_moe_dsa", mode="prefill",
                    attn_tp=1, dp=1, prefill_cp=True,
                    quantization="modelopt_fp4", runner="flashinfer_cutlass", a2a="none", architecture="sm120")
    for key, value in expected.items():
        if settings.get(key) != value:
            hint = f"; do not set {_FLAG} on decode" if key == "mode" else ""
            raise ValueError(f"{_FLAG} requires {key}={value!r}, got {settings.get(key)!r}{hint}")


def shared_overlap_enabled():
    value = os.environ.get(_SHARED_OVERLAP_FLAG, "0").lower()
    if value not in ("0", "1", "false", "true"):
        raise ValueError(f"{_SHARED_OVERLAP_FLAG} must be 0/1/false/true, got {value!r}")
    return value in ("1", "true")


def pcie_rs_enabled():
    value = os.environ.get(_PCIE_RS_FLAG, "0").lower()
    if value not in ("0", "1", "false", "true"):
        raise ValueError(f"{_PCIE_RS_FLAG} must be 0/1/false/true, got {value!r}")
    return value in ("1", "true")


def enabled(config, *, is_nextn=False):
    value = os.environ.get(_FLAG, "0").lower()
    if value not in ("0", "1", "false", "true"):
        raise ValueError(f"{_FLAG} must be 0/1/false/true, got {value!r}")
    overlap = shared_overlap_enabled()
    pcie_rs = pcie_rs_enabled()
    if is_nextn:
        return False
    if value in ("0", "false"):
        if overlap:
            raise ValueError(f"{_SHARED_OVERLAP_FLAG} requires {_FLAG}=1")
        if pcie_rs:
            raise ValueError(f"{_PCIE_RS_FLAG} requires {_FLAG}=1")
        return False
    from sglang.srt.layers.moe import get_moe_a2a_backend, get_moe_runner_backend
    from sglang.srt.runtime_context import get_disagg, get_flags, get_parallel
    from sglang.srt.utils.common import is_sm120
    p = get_parallel()
    validate_settings(dict(model_type=getattr(config, "model_type", None),
        mode=get_disagg().disaggregation_mode, tp=p.tp_size, cp=p.attn_cp_size,
        attn_tp=p.attn_tp_size, dp=p.attn_dp_size, ep=p.moe_ep_size, moe_tp=p.moe_tp_size,
        prefill_cp=p.enable_prefill_cp, quantization=get_flags().moe.quantization,
        runner=get_moe_runner_backend().value, a2a=get_moe_a2a_backend().value,
        architecture="sm120" if is_sm120() else "unsupported"))
    return True


def row_transport():
    # The specialized MoE completes its own CP RS (ordinary: TP AR). Residual
    # rows never leave their owner, and the boundary must not sum again.
    from sglang.srt.layers.layer_boundary.contracts import BatchVariant
    from sglang.srt.layers.layer_boundary.layout import Layout, TokenAxis, token_axis_sizes
    from sglang.srt.layers.layer_boundary.row_transport import ComputeTransport, RowTransport, TransportRows
    from sglang.srt.runtime_context import get_forward

    class LocalTransport(ComputeTransport):
        def __init__(self, hidden, rows):
            self.input, self.rows = hidden, rows
        def scope(self):
            return get_forward().scoped(mlp_reduce_scatter=True,
                defer_moe_finalize=False, moe_output_buffer=None)
        def release(self):
            self.input = None

    def bind(hidden, batch, context, rows, overlapped_rows):
        return LocalTransport(hidden, rows)

    table = {}
    for variant in (BatchVariant.ORDINARY, BatchVariant.CONTEXT_PARALLEL):
        cp = variant is BatchVariant.CONTEXT_PARALLEL
        source = Layout.sharded_over(TokenAxis.ATTN_DP,
            *((TokenAxis.ATTN_CP,) if cp else ()), axis_sizes=token_axis_sizes(cp_active=cp))
        table[variant] = TransportRows(source, source, source)
    return RowTransport(table, bind)


def gather_quantized_input(hidden, topk, scale, group):
    """Equal CP shards in rank-major order; swizzle only after concatenation."""
    import torch
    from flashinfer import nvfp4_block_scale_interleave
    from sglang.srt.layers.quantization.modelopt_quant import fp4_quantize
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput, TopKOutputChecker
    if not TopKOutputChecker.format_is_standard(topk):
        raise ValueError("CP FP4 requires materialized top-k IDs and weights")
    if hidden.dtype != torch.bfloat16 or hidden.ndim != 2 or hidden.shape[1] != 6144:
        raise ValueError("CP FP4 requires BF16 [tokens, 6144] activations")
    if hidden.shape[0]:
        packed, scales = fp4_quantize(hidden, scale, is_sf_swizzled_layout=False)
    else:
        packed = hidden.new_empty((0, 3072), dtype=torch.uint8)
        scales = hidden.new_empty((0, 384), dtype=torch.uint8)
    weights, ids, packed, scales = group.all_gatherv(
        [topk.topk_weights, topk.topk_ids, packed, scales])
    scales = nvfp4_block_scale_interleave(scales)
    return StandardDispatchOutput(packed, scales, StandardTopKOutput(weights, ids, None))


def _validate_loaded_layer(moe, group):
    import torch
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
    # Use the layer's loaded scale, not dispatcher.quant_config: the latter
    # intentionally stays None when the separate DP all-gather guard is false.
    scale = moe.experts.w13_input_scale_quant
    if scale.numel() != 1:
        raise ValueError("CP FP4 requires a scalar input global scale")
    gathered = group.all_gatherv([scale.reshape(1)])[0]
    if not bool(torch.isfinite(gathered).all() & (gathered > 0).all() & (gathered == gathered[0]).all()):
        raise ValueError("CP FP4 input global scales must be finite, positive and identical across TP")
    quant = moe.experts.quant_method
    if not isinstance(quant, ModelOptNvFp4FusedMoEMethod):
        raise ValueError("CP FP4 requires the ModelOpt NVFP4 CUTLASS method")
    if quant.quant_config.use_per_token_activation:
        raise ValueError("CP FP4 requires static NVFP4 activation scales")
    if not moe._shared_expert_tp1 or moe.num_fused_shared_experts != 0:
        raise ValueError("CP FP4 requires a separate replicated shared expert")
    # The shared expert supports online W8A8 FP8
    # (METAINFER_GLM53_ENABLE_SHARED_EXPERT_ONLINE_FP8=1). The overlap path only calls
    # moe._forward_shared_experts(), which is dtype-agnostic.
    if moe.shared_experts.gate_up_proj.weight.dtype not in (
        torch.bfloat16,
        torch.float8_e4m3fn,
    ):
        raise ValueError("CP FP4 shared expert must be BF16 or FP8")
    if moe.experts.moe_runner_config.apply_router_weight_on_input:
        raise ValueError("CP FP4 does not support input router weighting")
    logger.info("GLM53_CP_FP4 engaged layer=%s rank=%s scale=%s shared_overlap=%s",
                moe.layer_id, group.rank_in_group, scale.item(), shared_overlap_enabled())
    moe._cp_fp4_checked = True


def _reduce_scatter(local, routed, group):
    """Try quantized reduce-scatter, then PCIe IPC for eligible CP4/8K tensors.

    DeepInfer CPManager's reusable communication slab is the source idea. The
    installed FlashInfer kernel supports SM120; it uses BF16 wire/output with
    FP32 accumulation, so results need not be bitwise equal to NCCL BF16 SUM.
    Use the caller stream without extra fences on the common path. On a stream
    change, order the old stream before rebinding the single reusable slab.
    All workers use the same recipe and collectively ordered CP forwards.
    """
    import torch

    # Try FP8 to reduce communication volume when enabled. If the quantized
    # path is unavailable or fails, continue with PCIe IPC or the group
    # collective according to tensor shape and device support.
    if os.environ.get("METAINFER_GLM53_ENABLE_CP_FP4_REDUCE_SCATTER_QUANT", "0") == "1":
        try:
            from sglang.srt.distributed.device_communicators import quantized_collectives

            if quantized_collectives.reduce_scatter_rows(group, local, routed, "cp_rs"):
                return
        except Exception:
            pass

    if (not pcie_rs_enabled() or not local.is_cuda
            or local.dtype != torch.bfloat16 or routed.dtype != torch.bfloat16
            or tuple(local.shape) != (2048, 6144)
            or tuple(routed.shape) != (8192, 6144)
            or not local.is_contiguous() or not routed.is_contiguous()
            or local.device != routed.device or group.world_size != 4
            or torch.cuda.is_current_stream_capturing()):
        group.reduce_scatter_tensor(local, routed)
        return
    from sglang.srt.environ import envs
    if envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get():
        group.reduce_scatter_tensor(local, routed)
        return
    key = (group.device_group, local.device.index)
    current = torch.cuda.current_stream(local.device)
    state = _PCIE_RS_WORKSPACES.get(key)
    if state is None:
        from flashinfer.comm.pcie_ipc_collectives.reduce_scatter import PcieIpcReduceScatterWorkspace
        from flashinfer.comm.pcie_ipc_collectives.reduce_scatter_policy import (
            PcieIpcReduceScatterLaunchConfig, PcieIpcReduceScatterVariant,
        )
        stream = current
        with torch.cuda.stream(stream):
            # Initialization validates topology/config collectively. Do not catch
            # errors and silently fall back on only a subset of ranks.
            workspace = PcieIpcReduceScatterWorkspace(
                group.device_group, max_numel=local.numel(), dtype=local.dtype,
                max_blocks=32, tune_batches=(2048,),
            )
        config = PcieIpcReduceScatterLaunchConfig(
            32, 512, PcieIpcReduceScatterVariant.FLAT_ONE_PACK,
        )
        state = (stream, workspace, config)
        _PCIE_RS_WORKSPACES[key] = state
        logger.info("GLM53_CP_FP4_PCIE_RS engaged group=%s local_rows=2048 blocks=32 threads=512 accumulation=fp32",
                    group.unique_name)
    stream, workspace, config = state
    if stream != current:
        current.wait_stream(stream)
        workspace.rebind_stream()
        _PCIE_RS_WORKSPACES[key] = (current, workspace, config)
    routed.record_stream(current)
    local.record_stream(current)
    workspace.reduce_scatter(routed, out=local, config=config)


def reduce_scatter_with_shared(moe, hidden, routed, group, allocator=None):
    """Overlap only the existing BF16 shared expert and CP ReduceScatter.

    DeepInfer's event-delayed combine/shared_forward is the source idea. Keep
    the routed reduction and final shared add unchanged; no extra quantization.
    Capture stays serial until the CP+PP graph path is independently validated.
    """
    import torch

    if hidden.shape[0] == 0:
        return hidden
    local = torch.empty_like(hidden)
    overlap = (shared_overlap_enabled() and hidden.is_cuda
               and not torch.cuda.is_current_stream_capturing())
    if not overlap:
        _reduce_scatter(local, routed, group)
        shared = moe._forward_shared_experts(hidden, allocator)
    else:
        from sglang.srt.runtime_context import get_stream

        current = torch.cuda.current_stream(hidden.device)
        stream = get_stream("glm53_cp_fp4_shared")
        # This fence precedes RS so shared GEMMs do not inherit its wait.
        stream.wait_stream(current)
        try:
            with torch.cuda.stream(stream):
                hidden.record_stream(stream)
                shared = moe._forward_shared_experts(hidden, allocator)
            _reduce_scatter(local, routed, group)
        finally:
            # Protect input/allocator reuse and exception cleanup as well.
            current.wait_stream(stream)
        if shared is not None:
            shared.record_stream(current)
    return local if shared is None else local + shared


def forward(moe, hidden, batch, allocator=None):
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import maybe_fuse_routed_scale_and_shared_add
    from sglang.srt.models.deepseek_common.moe_transport import _every_row_routed
    from sglang.srt.runtime_context import get_forward, get_parallel
    p = get_parallel()
    # Capture's original local output buffer cannot hold the gathered MoE rows.
    with get_forward().scoped(mlp_reduce_scatter=True, defer_moe_finalize=False,
                              moe_output_buffer=None):
        if not is_cp_active(batch):
            pieces = moe.forward_normal(hidden, allocator, return_moe_output=True)
            routed = pieces.get_merged()
            if routed.numel():
                routed = p.tp_group.all_reduce(routed)
            if pieces.shared is not None:
                routed = routed + pieces.shared
            return routed
        if hidden.shape[0] == 0:
            return hidden
        if not getattr(moe, "_cp_fp4_checked", False):
            _validate_loaded_layer(moe, p.attn_cp_group)
        # Padding is not a prefix under CP. Route every local row just as the
        # original rank-major gather does; padded rows are discarded later.
        with _every_row_routed(batch, hidden.shape[0]):
            logits = moe.gate(hidden, allocator)
            topk = moe.topk(hidden, logits)
        dispatch = gather_quantized_input(hidden, topk,
            moe.experts.w13_input_scale_quant, p.attn_cp_group)
        combined = moe.experts.run_moe_core(dispatch_output=dispatch)
        routed = maybe_fuse_routed_scale_and_shared_add(moe.experts,
            combined.hidden_states, None, moe.routed_scaling_factor)
        return reduce_scatter_with_shared(moe, hidden, routed, p.attn_cp_group, allocator)



def prefill_autotune_layers(model):
    """Resident target MoE instances only; drafts and dense layers never opt in."""
    return [layer for layer in model.modules()
            if getattr(layer, "_glm53_cp_fp4", False)]


def autotune_prefill_kernels(model, num_tokens, *, dtype):
    """Tune packed dispatch inside the runner's TP-synchronized context.

    The runner owns cache load/save and TP timing synchronization. This local
    kernel warm-up performs no CP gather, reduction, or KV access.
    """
    layers = prefill_autotune_layers(model)
    if not layers:
        return 0
    import torch
    from flashinfer import nvfp4_block_scale_interleave
    from flashinfer.autotuner import AutoTuner
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.quantization.modelopt_quant import fp4_quantize
    from sglang.srt.runtime_context import get_forward

    if not AutoTuner.get().is_tuning_mode:
        raise RuntimeError("CP FP4 warm-up requires the runner autotune context")
    if dtype != torch.bfloat16 or num_tokens <= 0:
        raise ValueError("CP FP4 warm-up requires positive BF16 token rows")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("CP FP4 warm-up must precede graph capture")
    # These are complete MoE rows, not one CP shard. Do not multiply by CP size.
    # Match the existing CUTLASS tuning ceiling.
    num_tokens = min(num_tokens, 8192)
    with torch.inference_mode(), get_forward().scoped(
        mlp_reduce_scatter=True, defer_moe_finalize=False, moe_output_buffer=None
    ):
        device = layers[0].experts.w13_weight.device
        generator = torch.Generator(device=device)
        generator.manual_seed(20261102)
        hidden = torch.randn((num_tokens, 6144), device=device, dtype=dtype,
                             generator=generator).mul_(0.01)
        valid_rows = torch.tensor(num_tokens, device=device, dtype=torch.int32)
        for moe in layers:
            logits = moe.gate(hidden, None)
            topk = moe.topk(hidden, logits, num_token_non_padded=valid_rows)
            # Match production packed dtype/shape and flat swizzled scales.
            packed, scales = fp4_quantize(hidden, moe.experts.w13_input_scale_quant,
                                         is_sf_swizzled_layout=False)
            scales = nvfp4_block_scale_interleave(scales)
            dispatch = StandardDispatchOutput(packed, scales, topk)
            moe.experts.run_moe_core(dispatch_output=dispatch)
        del hidden, valid_rows, logits, topk, packed, scales, dispatch
    logger.info("GLM53_CP_FP4 autotuned packed MoE: layers=%d rows=%d", len(layers), num_tokens)
    return len(layers)
