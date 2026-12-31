"""Compare two operators with one fused kernel. Timing excludes JIT and input creation."""

import json
import statistics

import torch
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.layers.activation import SiluAndMul

from metainfer_kernels.quantization.silu_fp8 import silu_and_mul_quantize_fp8 as fused


@torch.inference_mode()
def measure(rows, repeats=200, rounds=10):
    x = torch.randn(rows, 4096, dtype=torch.bfloat16, device="cuda")
    x[0].zero_()
    activation = SiluAndMul()

    def separate(x):
        return sglang_per_token_quant_fp8(activation(x))

    codes, scales = fused(x)
    ref_codes, ref_scales = separate(x)
    if not torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8)):
        raise ValueError("FP8 code mismatch")
    if not torch.equal(scales, ref_scales):
        raise ValueError("FP32 scale mismatch")

    for _ in range(100):
        separate(x)
        fused(x)
    torch.cuda.synchronize()
    times = {"separate": [], "fused": []}
    for n in range(rounds):
        order = [("separate", separate), ("fused", fused)]
        for label, op in order if n % 2 == 0 else reversed(order):
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(repeats):
                op(x)
            end.record()
            end.synchronize()
            times[label].append(start.elapsed_time(end) * 1000 / repeats)
    medians = {k: statistics.median(v) for k, v in times.items()}
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "input_shape": list(x.shape),
                "bitwise_equal": True,
                "calls_per_round": repeats,
                "rounds_us": times,
                "median_us": medians,
                "latency_reduction_pct": 100 * (1 - medians["fused"] / medians["separate"]),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    torch.manual_seed(20261212)
    for rows in (896, 913):
        measure(rows)
