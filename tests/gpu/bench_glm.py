# SPDX-License-Identifier: Apache-2.0
"""Measure GLM-5.3 prefill KV packing on one SM120 GPU in the GLM worker.

Run with python bench_glm.py. An optional argument is the directory containing
the worker's sglang/kernels tree (the sglang package directory itself).
A = FP8 quantize_k_cache_separate + cat, B = NVFP4 pack_rows.
Both see the same synthetic BF16 inputs, one full CP4 shard per invocation.
Eager measures warmed host dispatch through completion of a batch of calls.
Graph measures GPU time for the same calls captured together, as an operator
diagnostic only. No collective, KV scatter, attention, JIT or model inference
is timed. Reconstruction errors describe the latent input, not model quality.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import torch
import triton

ROWS, CALLS, PAIRS = 2048, 32, 24
SEED = 5382


def load_kernel(root, name):
    # These two leaf modules depend only on torch and triton.
    file = root / "kernels" / "ops" / name
    spec = importlib.util.spec_from_file_location(file.stem, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, hashlib.sha256(file.read_bytes()).hexdigest()


def check(packed, latent, rope, width):
    if packed.shape != (ROWS, 1, width) or packed.dtype != torch.uint8:
        raise ValueError("Unexpected packed KV geometry")
    data = packed[:, 0]
    if not torch.equal(data[:, -128:], rope[:, 0].view(torch.uint8)):
        raise ValueError("BF16 RoPE bytes changed")
    # Both readers use four FP32 compute scales, each covering 128 latent values.
    scales = data[:, -144:-128].contiguous().view(torch.float32)
    if width == 656:
        fp8 = data[:, :512].contiguous().view(torch.float8_e4m3fn)
    else:
        # Mirror SM120 shared-memory staging. Unpack E2M1 low nibble first,
        # scale in FP16 per block of 16, then round with saturation to E4M3.
        raw = data[:, :256]
        codes = torch.stack((raw & 15, raw >> 4), -1).reshape(ROWS, 32, 16)
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
            dtype=torch.float16,
            device=data.device,
        )
        block = data[:, 256:320].contiguous().view(torch.float16)
        fp16 = lut[codes.long()] * block.unsqueeze(-1)
        fp8 = fp16.clamp(-448, 448).to(torch.float8_e4m3fn)
    restored = fp8.float().reshape(ROWS, 4, 128) * scales.unsqueeze(-1)
    ref = latent.float().reshape_as(restored)
    delta = restored - ref
    if not torch.isfinite(delta).all().item():
        raise ValueError("Non-finite reconstructed latent")
    return {
        "bytes_per_row": width,
        "bytes_per_shard": packed.numel(),
        "rope_exact": True,
        "latent_relative_l2": (delta.norm() / ref.norm()).item(),
        "latent_max_abs": delta.abs().max().item(),
    }


def repeat(fn):
    for _ in range(CALLS):
        result = fn()
    return result


def capture(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = repeat(fn)
    graph.replay()
    if not torch.equal(out, fn()):
        raise ValueError("Graph replay differs from eager output")
    return graph, out


def benchmark(arms, graph_mode):
    samples = {"fp8": [], "nvfp4": []}
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    stream = torch.cuda.current_stream()
    start.record()
    stop.record()
    stop.synchronize()
    for pair in range(PAIRS + 4):
        for label in ("fp8", "nvfp4") if pair % 2 == 0 else ("nvfp4", "fp8"):
            stream.synchronize()
            if graph_mode:
                start.record()
                arms[label][0].replay()
                stop.record()
                stop.synchronize()
                elapsed_us = start.elapsed_time(stop) * 1000
            else:
                begin = perf_counter_ns()
                repeat(arms[label])
                stream.synchronize()
                elapsed_us = (perf_counter_ns() - begin) / 1000
            if pair >= 4:
                samples[label].append(elapsed_us / CALLS)
    medians = {k: median(v) for k, v in samples.items()}
    return {
        "median_us_per_call": medians,
        "mad_us_per_call": {k: median(abs(x - medians[k]) for x in v) for k, v in samples.items()},
        "fp8_over_nvfp4_median_ratio": medians["fp8"] / medians["nvfp4"],
        "paired_us_per_call": samples,
    }


@torch.inference_mode()
def main():
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Select one SM120 GPU with CUDA_VISIBLE_DEVICES")
    default = Path("/sgl-workspace/sglang/python/sglang")
    if len(sys.argv) > 1:
        root = Path(sys.argv[1])
    elif default.is_dir():
        root = default
    else:
        root = Path(importlib.util.find_spec("sglang").origin).parent
    old, old_hash = load_kernel(root, "quantization/dsa_quant_k_cache.py")
    new, new_hash = load_kernel(root, "kvcache/glm_fp4_cache.py")
    if new.ROW_BYTES != 464:
        raise ValueError("Expected the GLM-5.3 NVFP4 464-byte layout")
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    kwargs = dict(device="cuda", dtype=torch.bfloat16, generator=gen)
    x = torch.randn((ROWS, 1, 512), **kwargs)
    rope = torch.randn((ROWS, 1, 64), **kwargs)
    arms = {
        "fp8": lambda: torch.cat(old.quantize_k_cache_separate(x, rope), dim=-1),
        "nvfp4": lambda: new.pack_rows(x, rope),
    }
    stats = {
        "scope": "single-rank pre-AllGather packing, reused normal BF16 inputs",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "kernel_sha256": {"fp8": old_hash, "nvfp4": new_hash},
        "seed": SEED,
        "rows": ROWS,
        "calls_per_sample": CALLS,
        "alternating_pairs": PAIRS,
        "discarded_pairs_per_mode": 4,
    }
    for name, width in (("fp8", 656), ("nvfp4", 464)):
        stats[name] = check(arms[name](), x, rope, width)
        repeat(arms[name])
    stats["eager_wall"] = benchmark(arms, False)
    graphs = {label: capture(fn) for label, fn in arms.items()}
    stats["graph_gpu"] = benchmark(graphs, True)
    stats["peak_torch_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    print(json.dumps(stats, allow_nan=False), flush=True)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
