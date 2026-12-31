"""Single-node GLM-5.3-Flash CP ReduceScatter, synthetic inputs, no weights.

Run each command inside the corresponding SGLang release environment:
    torchrun --standalone --nproc-per-node 8 bench_flash.py fp8
    torchrun --standalone --nproc-per-node 4 bench_flash.py int6
    torchrun --standalone --nproc-per-node 4 bench_flash.py int6 --compare-fp8
For the second supported INT6 shape, add --rows 6672.
"""

import argparse
import hashlib
import inspect
import json
import math
import os
import statistics
from datetime import timedelta
from pathlib import Path
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

# Release defaults relevant to the isolated collective. Preserve external overrides.
DEFAULTS = {
    "METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_MODE": "all",
    "METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_MIN_ROWS": "256",
    "METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_BLOCK_COLS": "1024",
    "NCCL_NET_DISABLE_INTRA": "1",
    "NCCL_IB_DISABLE": "1",
    "NCCL_MIN_NCHANNELS": "8",
    "NCCL_P2P_LEVEL": "SYS",
    "NCCL_SHM_DISABLE": "0",
    "NCCL_DEBUG": "WARN",
}
EXTRA = (
    "SGLANG_ENABLE_DETERMINISTIC_INFERENCE",
    "NCCL_ALGO",
    "NCCL_PROTO",
    "NCCL_MAX_NCHANNELS",
    "NCCL_P2P_DISABLE",
    "NCCL_CUMEM_ENABLE",
    "NCCL_NVLS_ENABLE",
    "TORCH_NCCL_BLOCKING_WAIT",
    "CUDA_LAUNCH_BLOCKING",
)


def summarize(samples):
    ordered = sorted(samples)
    pos = 0.95 * (len(samples) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return {
        "median_ms": statistics.median(samples),
        "p95_ms": ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo]),
        "samples_ms": samples,
    }


def fp8_copy(installed):
    """Disable just the INT6 row whitelist on a private copy of the live dispatcher.

    Keep the installed function, module, globals, closure and JIT kernels intact.
    Refuse different dispatchers rather than attempting to reconstruct a kernel.
    """
    code = installed.__code__
    shapes = (6672, 8192)
    source = inspect.getsource(installed)
    if (
        source.count("rows in (6672, 8192)") != 1
        or source.count("return wire6_reduce(") != 1
        or code.co_consts.count(shapes) != 1
        or "_cp_rs_sum_kernel" not in code.co_freevars
    ):
        raise RuntimeError("Expected the GLM Flash V2 INT6/FP8 CP dispatcher")
    constants = tuple(() if c == shapes else c for c in code.co_consts)
    return FunctionType(
        code.replace(co_consts=constants),
        installed.__globals__,
        installed.__name__,
        installed.__defaults__,
        installed.__closure__,
    )


def error_stats(torch, ref, out):
    a, b = ref.float(), out.float()
    diff = b - a
    aa, bb, ab, dd = (
        (left * right).sum(dtype=torch.float64) for left, right in ((a, a), (b, b), (a, b), (diff, diff))
    )
    metrics = torch.stack(((dd / aa).sqrt(), ab / (aa * bb).sqrt(), diff.abs().max().double()))
    if not torch.isfinite(metrics).all().item():
        raise ValueError("Nonfinite comparison against BF16")
    return metrics


def relative(candidate, baseline):
    ratio = candidate["median_ms"] / baseline["median_ms"]
    return {
        "median_speedup_x": 1 / ratio,
        "median_latency_change_pct": 100 * (ratio - 1),
    }


def benchmark(args, torch, dist, device):
    # Importing ops installs the actual release implementation on GroupCoordinator.
    from sglang.srt.layers.layer_boundary import ops
    from sglang.srt.distributed.parallel_state import GroupCoordinator

    rank, world = dist.get_rank(), dist.get_world_size()
    group = SimpleNamespace(world_size=world, device_group=dist.group.WORLD)
    torch.cuda.reset_peak_memory_stats()
    rng = torch.Generator(device=device).manual_seed(args.seed + rank)
    x = torch.randn((args.rows, 4096), device=device, dtype=torch.bfloat16, generator=rng)
    x.mul_(0.03)
    x.mul_(torch.rand((args.rows, 1), device=device, generator=rng) < 0.85)
    ref = x.new_empty((args.rows // world, 4096))
    out = torch.empty_like(ref)

    def native():
        dist.reduce_scatter_tensor(ref, x, op=dist.ReduceOp.SUM)

    def candidate():
        GroupCoordinator.reduce_scatter_tensor(group, out, x)

    variants = {args.wire: candidate}
    orders = [(0, 1), (1, 0)]
    if args.compare_fp8:
        installed = GroupCoordinator.reduce_scatter_tensor
        fallback = fp8_copy(installed)
        variants = {
            "fp8": lambda: fallback(group, out, x),
            "int6": lambda: installed(group, out, x),
        }
        # Reverse each triple, rotating BF16 so all positions are equally sampled.
        orders = [(0, 1, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1), (2, 0, 1), (1, 0, 2)]

    # Observe real NCCL sends once, without replacing the data path during timing.
    expected = {
        "fp8": [("torch.uint8", args.rows, 4096), ("torch.float32", args.rows, 32)],
        "int6": [("torch.uint8", args.rows, 3328)],
    }
    exchange = dist.all_to_all_single
    observed = {}
    errors = []

    def observe(dst, src, *a, **kw):
        packets.append((str(src.dtype), *src.shape))
        return exchange(dst, src, *a, **kw)

    native()
    for name, call in variants.items():
        packets = []
        with patch.object(dist, "all_to_all_single", observe):
            call()
        if packets != expected[name]:
            raise RuntimeError(f"Expected {name} but observed {packets}")
        observed[name] = packets
        errors.append(error_stats(torch, ref, out))

    calls = (native, *variants.values())
    for _ in range(args.warmup):
        for call in calls:
            call()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    end.synchronize()
    times = [[] for _ in calls]
    for i in range(args.pairs):
        for j in orders[i % len(orders)]:
            dist.barrier()
            torch.cuda.synchronize()
            start.record()
            calls[j]()
            end.record()
            end.synchronize()
            times[j].append(start.elapsed_time(end))

    stats = [
        torch.cuda.max_memory_allocated() / 2**20,
        torch.cuda.max_memory_reserved() / 2**20,
        *(v for series in times for v in series),
    ]
    local = torch.cat((*errors, torch.tensor(stats, dtype=torch.float64, device=device)))
    gathered = local.new_empty((world, local.numel()))
    dist.all_gather_into_tensor(gathered.view(-1), local)
    if rank:
        return
    rows = gathered.cpu().tolist()
    maxima = [max(col) for col in zip(*rows)]
    accuracy = {}
    for i, name in enumerate(variants):
        k = 3 * i
        accuracy[name] = {
            "reference": "BF16 NCCL sum on identical input, one untimed pair",
            "relative_l2_max_across_ranks": maxima[k],
            "cosine_min_across_ranks": min(row[k + 1] for row in rows),
            "max_abs": maxima[k + 2],
            "per_rank_l2_cosine_maxabs": [row[k : k + 3] for row in rows],
        }
    memory = 3 * len(variants)
    series = {}
    for i, name in enumerate(("bf16", *variants)):
        k = memory + 2 + i * args.pairs
        series[name] = summarize(maxima[k : k + args.pairs])
    comparisons = relative(series[args.wire], series["bf16"])
    if args.compare_fp8:
        comparisons = {
            "int6_vs_fp8": relative(series["int6"], series["fp8"]),
            "int6_vs_bf16": comparisons,
            "fp8_vs_bf16": relative(series["fp8"], series["bf16"]),
            "fp8_note": "Same installed CP4 function with the INT6 shape whitelist disabled on a private copy",
            "order_cycle": [[list(series)[i] for i in order] for order in orders],
        }
    result = {
        "op": "GLM-5.3-Flash CP ReduceScatter, synthetic activations",
        "wire": args.wire,
        "source_sha256": hashlib.sha256(Path(ops.__file__).read_bytes()).hexdigest(),
        "world_size": world,
        "input_shape_per_rank": list(x.shape),
        "output_shape_per_rank": list(ref.shape),
        "observed_all_to_all_inputs": observed if args.compare_fp8 else observed[args.wire],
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
            "env": {k: os.environ[k] for k in (*DEFAULTS, *EXTRA) if k in os.environ},
        },
        "accuracy": accuracy if args.compare_fp8 else accuracy[args.wire],
        "timing": {
            "scope": "CUDA events, max rank per call, alternating AB/BA, excluding barriers, JIT, warmup and accuracy",
            "baseline": "NCCL BF16 ReduceScatter to preallocated output",
            "candidate": "Release dispatch, quantization, NCCL exchange, FP32 sum to preallocated BF16 output",
            "warmup_pairs": args.warmup,
            "measured_pairs": args.pairs,
            **series,
            **comparisons,
        },
        "peak_pytorch_mib_max_rank": {
            "allocated": maxima[memory],
            "reserved": maxima[memory + 1],
        },
    }
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wire", choices=["fp8", "int6"])
    parser.add_argument(
        "--compare-fp8",
        action="store_true",
        help="Also time the same-shape FP8 fallback in the four-GPU INT6 image",
    )
    parser.add_argument("--rows", type=int)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--pairs", type=int, default=30)
    args = parser.parse_args()
    if args.compare_fp8 and args.wire != "int6":
        parser.error("--compare-fp8 requires the INT6 image and int6 mode")
    world = 8 if args.wire == "fp8" else 4
    if any(int(os.environ.get(k, 0)) != world for k in ("WORLD_SIZE", "LOCAL_WORLD_SIZE")):
        parser.error(f"Use torchrun --standalone --nproc-per-node {world} for {args.wire}")
    if args.rows is None:
        args.rows = 2048 * world
    if args.wire == "int6" and args.rows not in (6672, 8192):
        parser.error("INT6 requires 6672 or 8192 rows")
    if not 256 <= args.rows <= 16384 or args.rows % world:
        parser.error("Use 256 to 16384 rows divisible by world size")
    if args.warmup < 1 or args.pairs < 2 or args.pairs % 2:
        parser.error("Use positive --warmup and a positive even --pairs")
    # Importing SGLang also installs MoE hooks. The standalone benchmark
    # bypasses the serving launcher, so read their paths from the same profile.
    model = "glm53-flash-nvfp4" if args.wire == "int6" else "glm53-flash-fp8"
    profile = Path("/app/profiles") / f"{model}.json"
    if profile.is_file():
        settings = json.loads(profile.read_text())["roles"]["standalone"]["env"]
        for key, val in settings.items():
            if key.startswith("METAINFER_GLM_FLASH_") and key.endswith(
                ("_LOG_DIR", "_CHECK_TRIGGER_FILE", "_CHECK_LIMIT")
            ):
                os.environ.setdefault(key, val)
    for key, val in DEFAULTS.items():
        os.environ.setdefault(key, val)
    if os.environ["METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_MODE"] != "all":
        parser.error("Both paths require METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_MODE=all")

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
