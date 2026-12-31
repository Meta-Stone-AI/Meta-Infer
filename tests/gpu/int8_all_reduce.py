"""Exercise quantized all-reduce variants and the Meta-Infer dispatcher.

Run with torchrun on two, four or eight locally connected GPUs. The normal
path uses the packaged binary. For a JIT-only test set the build directory
to an empty writable directory and use --jit.
"""

import argparse
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jit", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=device)

    from metainfer_kernels.communication import int8_all_reduce as ar

    if args.jit:
        # Have rank 0 fill the cache before other processes read it.
        build_dir = Path(os.environ["METAINFER_INT8_ALL_REDUCE_BUILD_DIR"])
        ar._SO_DIRS = [str(build_dir)]
        if rank == 0:
            assert not list(build_dir.glob("*.so")), "use an empty build directory"
            ar._load_ext()
        dist.barrier()
    ext = ar._load_ext()
    if args.jit:
        assert Path(ext.__file__).parent == build_dir
    else:
        assert Path(ext.__file__).parent == Path("/opt/meta-infer/lib/int8_all_reduce")
    assert sys.modules[ar._EXTENSION] is ext
    assert ext.buffer_bytes(8192) == torch.ops.metainfer.int8_all_reduce_buffer_bytes(8192)
    op = ar.Int8AllReduce(dist.group.WORLD, device, max_tokens=128)
    torch.manual_seed(rank + 573)
    x = torch.randn(64, op.hidden, device=device, dtype=torch.bfloat16)
    expected = x.float()
    dist.all_reduce(expected)
    assert op.eligible(x)
    for variant in ("g16", "g32", "g64", "g128", "b", "bp"):
        os.environ["METAINFER_INT8_ALL_REDUCE_VARIANT"] = variant
        current = ar._VARIANTS[variant]
        result = op.run(x)
        out = torch.empty_like(x)
        params = (op.bases, x, out, op.rank, x.numel(), op.maxn, 3)
        getattr(torch.ops.metainfer, current)(*params)
        assert torch.equal(result, out)
        error = (result.float() - expected).norm() / expected.norm()
        assert error.item() < 0.02, (variant, rank, error.item())
        if not rank:
            print(f"PASS {variant}: relative L2 {error.item():.6f}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
