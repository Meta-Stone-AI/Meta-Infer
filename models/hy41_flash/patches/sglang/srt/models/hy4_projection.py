"""Inference-only E4M3 GEMM. No model writes or FP4 activation path."""

import torch
from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant


def prepare(w, prec):
    assert prec == "fp8"
    return scaled_fp8_quant(w.contiguous())


def project(x, weights, prec):
    assert prec == "fp8"
    a, sa = scaled_fp8_quant(x)
    b, sb = weights
    return torch._scaled_mm(a, b.T, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=True)
