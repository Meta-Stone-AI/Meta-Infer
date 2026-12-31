import torch
import triton
import triton.language as tl

@triton.jit
def _silu_row_quant(x, q, scales, K: tl.constexpr, BLOCK: tl.constexpr, WARP_QUANT: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    gate = tl.load(x + row * 2 * K + idx, idx < K, other=0.).to(tl.float32)
    up = tl.load(x + row * 2 * K + K + idx, idx < K, other=0.).to(tl.float32)
    expo = tl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", constraints="=f,f", args=[gate * -1.4426950408889634], dtype=tl.float32, is_pure=True, pack=1)
    recip = tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", constraints="=f,f", args=[1. + expo], dtype=tl.float32, is_pure=True, pack=1)
    value = (gate * recip * up).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(value), axis=0)
    scale = tl.div_rn(amax, 448.)
    code = tl.where(scale == 0, (0. if WARP_QUANT else 448.), value * tl.div_rn(1., scale))
    tl.store(scales + row, scale)
    tl.store(q + row * K + idx, tl.maximum(-448., tl.minimum(448., code)), idx < K)

def silu_and_mul_quantize_fp8(x):
    """Compute SiLU(gate) * up and return rowwise FP8 codes and FP32 scales."""
    rows, double_width = x.shape
    k = double_width // 2
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and k*2 == double_width
    q = torch.empty((rows,k),device=x.device,dtype=torch.float8_e4m3fn)
    s = torch.empty((rows,1),device=x.device,dtype=torch.float32)
    _silu_row_quant[(rows,)](x,q,s,k,triton.next_power_of_2(k), rows >= 16 * torch.cuda.get_device_properties(x.device).multi_processor_count)
    return q,s
