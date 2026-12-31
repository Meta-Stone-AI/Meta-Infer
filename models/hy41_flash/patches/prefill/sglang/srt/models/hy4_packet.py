"""Replicated layer-major FP8 KV cache for equal interleaved CP2 batches."""

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.quantization.dsa_quant_k_cache import _quantize_k_cache_fast


@triton.jit
def _kv_restore(P, A, B, N: tl.constexpr):
    i = tl.program_id(0)
    src = ((i % 2) * N + i // 2) * 164
    j = tl.arange(0, 256)
    tl.store(A + 132 * i + j, tl.load(P + src + j, j < 132, 0), j < 132)
    u = tl.arange(0, 32)
    tl.store(B + 32 * i + u, tl.load(P + src + 132 + u))


def packet(nope, rope, ue, gather):
    n = nope.shape[0]
    q = _quantize_k_cache_fast(nope.reshape(n, 512), rope.reshape(n, 64), scale_ue8m0=ue)
    raw = gather(q.view(torch.bfloat16)).view(torch.int32)
    a = raw.new_empty((n * 2, 1, 132))
    b = raw.new_empty((n * 2, 1, 32))
    _kv_restore[(2 * n,)](raw, a, b, n, num_warps=2)
    return a.view(torch.uint8), b.view(torch.uint8)
