"""SM12x native block-FP8 chain adapted to SGLang's gate/up row order.

Original installed FlashInfer modules are loaded in isolated namespaces; their
files and global factories remain unchanged. Full expert weights are aliases.
"""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
import cutlass
import cutlass.cute as cute
from flashinfer.tllm_enums import ActivationType
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils import moe_activation
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_fp8_fc1_act_q1 as native_fc1
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp8_fc2_finalize import cute_dsl_sm12x_fc2_finalize_fp8
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp8_q0_route_triton import (
    make_fp8_q0_route_workspace, fp8_q0_route_triton,
)


class GateFirstSwiGLU(moe_activation.SwiGLUActivation):
    @cute.jit
    def __call__(self, first, second):
        # SGLang has [gate, up], while the native chain labels them [up, gate].
        # Keep the result in the first accumulator expected by its epilogue.
        for i in cutlass.range_constexpr(cute.size(first)):
            gate, up = first[i], second[i]
            if cutlass.const_expr(self.swiglu_limit is not None):
                gate = cute.math.min(gate, self.swiglu_limit)
                up = cute.math.max(-self.swiglu_limit, cute.math.min(up, self.swiglu_limit))
            sigmoid = cute.arch.rcp_approx(1.0+cute.math.exp(-gate, fastmath=self.fastmath))
            first[i] = gate*sigmoid*up
        return first


def _factory(activation, fastmath=False, swiglu_limit=None, *situ_parameters, **kwargs):
    if activation is not ActivationType.Swiglu:
        raise ValueError('Only GLM SwiGLU is adapted')
    return GateFirstSwiGLU(fastmath, swiglu_limit)


def _isolated_fc1():
    package = 'flashinfer.fused_moe.cute_dsl.blackwell_sm12x'
    directory = Path(native_fc1.__file__).parent

    def load(stem, source):
        name = package+'.'+stem
        spec = importlib.util.spec_from_file_location(name, directory/source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    kernel = load('gate_first_kernel', 'kernel_moe_fp8_fc1_act_q1.py')
    kernel.moe_activation = SimpleNamespace(**vars(moe_activation))
    kernel.moe_activation.make_gated_activation = _factory
    wrapper = load('gate_first_fc1', 'moe_fp8_fc1_act_q1.py')
    for key in ['GRAN_K', 'QUANT_EPIS', 'CuteDslSm120MoeFp8Fc1ActQ1', 'is_swapab', 'make_args', 'make_cfg']:
        setattr(wrapper, key, getattr(kernel, key))
    return wrapper


FC1 = _isolated_fc1()


class ExpertOp:
    def __init__(self, w13, w2, scale13, scale2, limit=10.0):
        assert w13.dtype == w2.dtype == torch.float8_e4m3fn
        assert w13.is_contiguous() and w2.is_contiguous()
        self.w13, self.w2 = w13, w2
        self.s13 = scale13.transpose(1, 2).contiguous()
        self.s2 = scale2.transpose(1, 2).contiguous()
        self.E, self.N, self.H = w13.shape
        self.I = self.N//2
        assert w2.shape == (self.E, self.H, self.I)
        assert self.s13.shape == (self.E, self.H//128, self.N//128)
        assert self.s2.shape == (self.E, self.I//128, self.H//128)
        self.limit = limit
        self.workspace = {}

    def __call__(self, x, ids, weights):
        assert x.dtype == torch.bfloat16 and x.shape[1] == self.H
        ids = ids.to(torch.int32).contiguous()
        weights = weights.to(torch.float32).contiguous()
        key = (x.shape[0], ids.shape[1], torch.cuda.current_stream().cuda_stream)
        if key not in self.workspace:
            route = make_fp8_q0_route_workspace(x, ids, self.E)
            pairs = x.shape[0]*ids.shape[1]
            q1 = torch.empty((pairs, self.I), device=x.device, dtype=torch.float8_e4m3fn)
            sf1 = torch.zeros(FC1.out_sf_shape(pairs, self.I, self.E), device=x.device, dtype=torch.float32)
            self.workspace[key] = route, q1, sf1
        route, q1, sf1 = self.workspace[key]
        # Fresh output preserves callers that retain draft/layer results.
        # Only internal, sequentially consumed temporary buffers are cached.
        output = torch.zeros_like(x)
        offsets, token_map, route_weights, a_q, a_scale = fp8_q0_route_triton(
            x, ids, weights, self.E, workspace=route)
        FC1.cute_dsl_sm12x_fc1_act_q1_fp8(a_q, a_scale, self.w13, self.s13, offsets,
            enable_pdl=False, out_q=q1, out_sf=sf1, activation=ActivationType.Swiglu,
            swiglu_limit=self.limit)
        cute_dsl_sm12x_fc2_finalize_fp8(q1, sf1, self.w2, self.s2, offsets, token_map,
            route_weights, x.shape[0], enable_pdl=False, out=output)
        return output
