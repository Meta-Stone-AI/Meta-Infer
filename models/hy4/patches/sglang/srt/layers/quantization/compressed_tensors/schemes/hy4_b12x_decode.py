"""Use B12x for selected Hy4 NVFP4 Decode graph sizes."""

import os
from weakref import WeakValueDictionary


_WORKSPACES = WeakValueDictionary()


def b12x_max_rows():
    rows = int(os.environ.get("METAINFER_HY4_DECODE_B12X_MAX_ROWS", "0"))
    if not 0 <= rows <= 168:
        raise ValueError("METAINFER_HY4_DECODE_B12X_MAX_ROWS must be between 0 and 168")
    return rows


def prepare_b12x(layer, config, max_rows):
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
    from flashinfer.fused_moe import B12xMoEWrapper

    if (
        tuple(layer.w13_weight.shape) != (256, 512, 3072)
        or tuple(layer.w2_weight.shape) != (256, 6144, 128)
        or config.moe_ep_size != 1
        or config.moe_tp_size != 8
        or config.apply_router_weight_on_input
        or config.no_combine
    ):
        raise ValueError(
            "B12x expects the Hy4 NVFP4 TP8 Decode weight and routing layouts"
        )
    alpha, beta, limit = (tensor[0].item() for tensor in layer._cutlass_swiglu_params)
    if (alpha, beta, limit) != (1.0, 0.0, 10.0):
        raise ValueError("B12x expects the pinned Hy4 SwiGLU parameters")
    layer._hy4_b12x_scales = (
        convert_sf_to_mma_layout(layer.w13_weight_scale, 512, 6144, 256),
        convert_sf_to_mma_layout(layer.w2_weight_scale, 6144, 256, 256),
        layer.w13_input_scale_quant.reciprocal(),
        layer.w2_input_scale_quant.reciprocal(),
    )
    device = str(layer.w13_weight.device)
    key = (device, max_rows)
    owner = _WORKSPACES.get(key)
    shared = (
        {}
        if owner is None
        else {
            "shared_static_workspace": owner._static_workspace,
            "shared_dynamic_workspace": owner._dynamic_workspace,
        }
    )
    wrapper = B12xMoEWrapper(
        256,
        8,
        6144,
        256,
        use_cuda_graph=True,
        max_num_tokens=max_rows,
        device=device,
        activation="swigluoai_uninterleave",
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        swiglu_limit=10.0,
        quant_mode="nvfp4",
        **shared,
    )
    # Decode target layers run sequentially on the same forward stream. Each
    # layer keeps its own output and its own prepared weight views.
    if owner is None:
        _WORKSPACES[key] = wrapper
    else:
        layer._hy4_b12x_workspace_owner = owner
    layer._hy4_b12x_runner = wrapper
    layer._hy4_b12x_max_rows = max_rows


def b12x_forward(layer, dispatch_output):
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    import torch

    x = dispatch_output.hidden_states
    if x.dtype != torch.bfloat16 or dispatch_output.hidden_states_scale is not None:
        raise ValueError("B12x Decode requires the unpacked BF16 activation input")
    topk = dispatch_output.topk_output
    s1, s2, a1, a2 = layer._hy4_b12x_scales
    result = layer._hy4_b12x_runner.run(
        x.contiguous(),
        layer.w13_weight,
        s1,
        layer.w2_weight,
        s2,
        topk.topk_ids.int().contiguous(),
        topk.topk_weights.float().contiguous(),
        w1_alpha=layer.w13_weight_scale_2,
        w2_alpha=layer.g2_alphas,
        input_global_scale=a1,
        fc2_input_scale=a2,
    )
    return StandardCombineInput(hidden_states=result)
