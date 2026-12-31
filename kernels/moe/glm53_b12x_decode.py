"""GLM TP8 small-batch B12x path with unchanged native CUTLASS fallback.

Checkpoint FP4 payloads and block scales retain their original storage. MMA
scale tensors are views. Identically shaped layers share sequential workspace,
while each layer keeps its own alpha and weight preparation caches.
"""
import logging
import torch

_CONTEXTS = {}
_SHARED = {}
_STATS = {'calls': 0, 'contexts': 0, 'fallbacks': 0}
_LOG = logging.getLogger(__name__)


def try_run(*, x, x_sf, topk_ids, topk_weights, quant_info, runner_config,
            output, enable_alltoall=False):
    eligible = (
        quant_info.quant_type == 'fp4'
        and not enable_alltoall
        and x_sf is None
        and x.dtype == torch.bfloat16
        and x.ndim == 2 and x.shape[1] == 6144
        and 1 <= x.shape[0] <= 16
        and runner_config.moe_tp_size == 8
        and runner_config.moe_ep_size == 1
        and runner_config.activation == 'silu'
        and getattr(runner_config, 'gemm1_clamp_limit', None) is None
        and quant_info.swiglu_alpha is None
        and quant_info.swiglu_beta is None
        and quant_info.swiglu_limit is None
    )
    if not eligible:
        _STATS['fallbacks'] += 1
        return False

    capacity = 8 if x.shape[0] <= 8 else 32
    w1 = quant_info.w13_weight.view(torch.uint8)
    w2 = quant_info.w2_weight.view(torch.uint8)
    q = quant_info.quant_scales
    assert len(q) == 6
    assert tuple(w1.shape) == (256, 512, 3072)
    assert tuple(w2.shape) == (256, 6144, 128)
    assert q[0].numel() in (1, 256) and q[3].numel() in (1, 256)
    assert tuple(topk_ids.shape) == tuple(topk_weights.shape) == (x.shape[0], 8)
    assert output.dtype == torch.bfloat16 and tuple(output.shape) == tuple(x.shape)
    key = (capacity, w1.data_ptr(), w2.data_ptr(), *(v.data_ptr() for v in q))
    context = _CONTEXTS.get(key)
    if context is None:
        assert not torch.cuda.is_current_stream_capturing(), 'Warm the B12x layer before graph capture'
        from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
        from flashinfer.fused_moe.cute_dsl.b12x_moe import B12xMoEWrapper

        resource_key = (x.device.index, 256, 6144, 256, 8, capacity)
        first = _SHARED.get(resource_key)
        shared = {} if first is None else {
            'shared_static_workspace': first._static_workspace,
            'shared_dynamic_workspace': first._dynamic_workspace,
            'shared_output': first._moe_output,
        }
        with torch.inference_mode(False):
            wrapper = B12xMoEWrapper(
                num_experts=256, top_k=8, hidden_size=6144, intermediate_size=256,
                use_cuda_graph=True, max_num_tokens=capacity, quant_mode='nvfp4',
                device=str(x.device), **shared)
            if first is None:
                _SHARED[resource_key] = wrapper
            sf1 = convert_sf_to_mma_layout(q[1].view(torch.uint8).reshape(-1),
                                          m=512, k=6144, num_groups=256, sf_vec_size=16)
            sf2 = convert_sf_to_mma_layout(q[4].view(torch.uint8).reshape(-1),
                                          m=6144, k=256, num_groups=256, sf_vec_size=16)
            # CUTLASS's activation scales are quantization inverses. Its FC1
            # alpha already includes the checkpoint activation decode scale.
            a1 = q[0].to(torch.float32).reciprocal().contiguous()
            a2 = q[3].to(torch.float32).reciprocal().contiguous()
            alpha1 = (q[2].to(torch.float32) * q[0].to(torch.float32)).contiguous()
            alpha2 = q[5].to(torch.float32)
        assert sf1.untyped_storage().data_ptr() == q[1].untyped_storage().data_ptr()
        assert sf2.untyped_storage().data_ptr() == q[4].untyped_storage().data_ptr()
        context = {'wrapper': wrapper, 'w1': w1, 'w2': w2,
                   'sf1': sf1, 'sf2': sf2, 'a1': a1, 'a2': a2,
                   'alpha1': alpha1, 'alpha2': alpha2, 'source_scales': q}
        _CONTEXTS[key] = context
        _STATS['contexts'] += 1
        if _STATS['contexts'] == 1:
            _LOG.warning('GLM53 B12x decode enabled: TP8, BF16 input, rows1..16, separate8/32 shared workspaces; native CUTLASS fallback for other shapes')

    result = context['wrapper'].run(
        x=x, token_selected_experts=topk_ids.to(torch.int32),
        token_final_scales=topk_weights.to(torch.float32),
        w1_weight=context['w1'], w1_weight_sf=context['sf1'],
        w2_weight=context['w2'], w2_weight_sf=context['sf2'],
        w1_alpha=context['alpha1'], input_global_scale=context['a1'],
        fc2_input_scale=context['a2'], w2_alpha=context['alpha2'])
    output.copy_(result)
    _STATS['calls'] += 1
    return True


def workspace_proof():
    return dict(_STATS, unique_workspace_sets=len(_SHARED),
                unique_static_workspaces=len({id(x['wrapper']._static_workspace) for x in _CONTEXTS.values()}),
                unique_outputs=len({x['wrapper']._moe_output.data_ptr() for x in _CONTEXTS.values()}),
                weights_requantized=False, blockscales_are_views=True)
