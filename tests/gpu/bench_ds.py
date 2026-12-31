"""Benchmark DeepSeek-V4.1-Flash CP ReduceScatter on one NCCL node.

Run inside the matching SGLang environment with eight visible GPUs:
    torchrun --standalone --nproc-per-node 8 bench_ds.py
Use --source /path/to/dsv41_cp_fp8_collectives.py to load a checkout explicitly.
The quantizer still comes from the installed SGLang package. No model is loaded.
"""

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import os
import statistics
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

DEFAULT_ENV = {
    "NCCL_NET_DISABLE_INTRA": "1",
    "NCCL_P2P_LEVEL": "SYS",
    "NCCL_SHM_DISABLE": "0",
    "NCCL_DEBUG": "WARN",
    "METAINFER_DSV41_ENABLE_CP_MXFP8": "1",
    "METAINFER_DSV41_ENABLE_CP_RS_QUANT": "1",
    "METAINFER_DSV41_ENABLE_CP_AR_QUANT": "1",
    "METAINFER_DSV41_ENABLE_CP_AG_QUANT": "0",
}
NCCL_SETTINGS = (
    "NCCL_ALGO",
    "NCCL_PROTO",
    "NCCL_MIN_NCHANNELS",
    "NCCL_MAX_NCHANNELS",
    "NCCL_P2P_DISABLE",
    "NCCL_IB_DISABLE",
    "NCCL_CUMEM_ENABLE",
    "NCCL_NVLS_ENABLE",
    "TORCH_NCCL_BLOCKING_WAIT",
    "CUDA_LAUNCH_BLOCKING",
)


def load_wire(source):
    if source is None:
        from sglang.srt.layers import dsv41_cp_fp8_collectives as wire
    else:
        spec = importlib.util.spec_from_file_location("ds_cp_wire", source)
        if spec is None or spec.loader is None:
            raise ValueError("Pass the path to dsv41_cp_fp8_collectives.py")
        wire = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wire)
    return wire


class RequireTriton(logging.Handler):
    """Stop before the runtime's larger eager fallback can distort the result."""

    def emit(self, record):
        if "vectorized fallback" in record.getMessage():
            raise RuntimeError("CP Triton accumulation failed. Check the JIT environment.")


def summarize(samples):
    ordered = sorted(samples)
    pos = 0.95 * (len(samples) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return {
        "median_ms": statistics.median(samples),
        "p95_ms": ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo]),
        "samples_ms": samples,
    }


def benchmark(args, torch, dist, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    wire = load_wire(args.source)
    if hasattr(wire, "reduce_scatter"):
        if world != 8:
            raise ValueError("The unified DeepSeek operator requires CP8")
        group = SimpleNamespace(world_size=world, all_to_all_single=dist.all_to_all_single)
        run_scatter = lambda x: wire.reduce_scatter(x, group)
    else:
        # Explicit --source may still point to the frozen CP4/CP8 adapter.
        wire.logger.setLevel(logging.DEBUG)
        wire.logger.addHandler(RequireTriton())
        run_scatter = lambda x: wire.quant_wire_reduce_scatter(x, dist, world, rank)
    source_hash = hashlib.sha256(Path(wire.__file__).read_bytes()).hexdigest()
    torch.cuda.reset_peak_memory_stats()
    rng = torch.Generator(device=device).manual_seed(args.seed + rank)
    x = torch.randn((args.rows, 5120), device=device, dtype=torch.bfloat16, generator=rng)
    x.mul_(0.03)
    x.mul_(torch.rand((args.rows, 1), device=device, generator=rng) < 0.85)
    ref = x.new_empty((args.rows // world, x.shape[1]))

    def native():
        dist.reduce_scatter_tensor(ref, x, op=dist.ReduceOp.SUM)
        return ref

    def quantized():
        # The operator only needs group.all_to_all_single. Both paths use WORLD.
        result = run_scatter(x)
        if result is None:
            raise RuntimeError("FP8 ReduceScatter did not engage")
        return result

    # Untimed correctness check. Reduce in FP64 after converting BF16 shards to FP32.
    native()
    got = quantized()
    if got.shape != ref.shape or got.dtype != ref.dtype:
        raise RuntimeError("Unexpected FP8 output shape or dtype")
    a, b = ref.float(), got.float()
    diff = b - a
    aa, bb, ab, dd = (
        (left * right).sum(dtype=torch.float64) for left, right in ((a, a), (b, b), (a, b), (diff, diff))
    )
    metrics = torch.stack(((dd / aa).sqrt(), ab / (aa * bb).sqrt(), diff.abs().max().double()))
    del got, a, b, diff
    if not torch.isfinite(metrics).all().item():
        raise ValueError("Nonfinite comparison against the BF16 reference")

    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    for _ in range(args.warmup):
        native()
        quantized()
        torch.cuda.synchronize()
    start.record()
    end.record()
    end.synchronize()

    # One operation per interval. Swap order to balance warm-cache and clock effects.
    times = [[], []]
    ops = (native, quantized)
    for i in range(args.pairs):
        for j in (i % 2, 1 - i % 2):
            dist.barrier()
            torch.cuda.synchronize()
            start.record()
            ops[j]()
            end.record()
            end.synchronize()
            times[j].append(start.elapsed_time(end))

    local = torch.cat(
        (
            metrics,
            torch.tensor(
                [
                    torch.cuda.max_memory_allocated() / 2**20,
                    torch.cuda.max_memory_reserved() / 2**20,
                    *times[0],
                    *times[1],
                ],
                dtype=torch.float64,
                device=device,
            ),
        )
    )
    all_rows = torch.empty((world, local.numel()), device=device, dtype=local.dtype)
    dist.all_gather_into_tensor(all_rows.view(-1), local)
    if rank:
        return
    rows = all_rows.cpu().tolist()
    maxima = [max(column) for column in zip(*rows)]
    baseline = summarize(maxima[5 : 5 + args.pairs])
    candidate = summarize(maxima[5 + args.pairs :])
    ratio = candidate["median_ms"] / baseline["median_ms"]
    result = {
        "op": "DeepSeek-V4.1-Flash CP ReduceScatter, synthetic activations",
        "source_sha256": source_hash,
        "world_size": world,
        "input_shape_per_rank": list(x.shape),
        "output_shape_per_rank": list(ref.shape),
        "input": {
            "dtype": "bf16",
            "seed_plus_rank": args.seed,
            "normal_std": 0.03,
            "nonzero_row_probability": 0.85,
        },
        "environment": {
            "gpu_rank0": torch.cuda.get_device_name(device),
            "sm": torch.cuda.get_device_capability(device),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "nccl": torch.cuda.nccl.version(),
            "env": {key: os.environ[key] for key in (*DEFAULT_ENV, *NCCL_SETTINGS) if key in os.environ},
        },
        "accuracy": {
            "reference": "BF16 NCCL sum on identical input, one untimed pair",
            "relative_l2_max_across_ranks": maxima[0],
            "cosine_min_across_ranks": min(row[1] for row in rows),
            "max_abs": maxima[2],
            "per_rank_l2_cosine_maxabs": [row[:3] for row in rows],
        },
        "timing": {
            "scope": "CUDA events, max rank per call, alternating AB/BA, excluding barriers, JIT, warmup and accuracy",
            "baseline": "NCCL BF16 ReduceScatter to preallocated output",
            "candidate": "SGLang E4M3 group128 quantization, NCCL payload and scale all-to-alls, Triton FP32 sum to BF16",
            "warmup_pairs": args.warmup,
            "measured_pairs": args.pairs,
            "bf16": baseline,
            "fp8": candidate,
            "median_speedup_x": 1 / ratio,
            "median_latency_change_pct": 100 * (ratio - 1),
        },
        "peak_pytorch_mib_max_rank": {"allocated": maxima[3], "reserved": maxima[4]},
    }
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--rows", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--pairs", type=int, default=30)
    args = parser.parse_args()
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world not in (4, 8) or world != int(os.environ.get("LOCAL_WORLD_SIZE", 0)):
        parser.error("Use torchrun --standalone with 4 or 8 local processes")
    if not 0 < args.rows <= 32768 or args.rows % (128 * world):
        parser.error("--rows must be a multiple of 128 * world_size in [1, 32768]")
    if args.warmup < 1 or args.pairs < 2 or args.pairs % 2:
        parser.error("Use positive --warmup and a positive even --pairs")
    for key, value in DEFAULT_ENV.items():
        os.environ.setdefault(key, value)
    if os.environ["METAINFER_DSV41_ENABLE_CP_RS_QUANT"] != "1":
        parser.error("Set METAINFER_DSV41_ENABLE_CP_RS_QUANT=1")

    import torch
    import torch.distributed as dist

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
    try:
        with torch.no_grad():
            benchmark(args, torch, dist, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
