import argparse
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--build", required=True)
    parser.add_argument("--cutlass", required=True)
    args = parser.parse_args()
    src = Path(args.src).resolve()
    build = Path(args.build).resolve()
    build.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MAX_JOBS", "8")
    module = load(
        name="hpc_ihc_sm120",
        sources=[
            str(src / "src/iHC/entry.cc"),
            str(src / "src/iHC/iHC.cu"),
            str(src / "src/utils/utils.cc"),
        ],
        extra_include_paths=[str(src), args.cutlass],
        extra_cflags=["-O3", "-DHPC_TARGET_ARCH=120"],
        extra_cuda_cflags=[
            "-O3",
            "-DHPC_TARGET_ARCH=120",
            "-gencode=arch=compute_120,code=sm_120",
            "--expt-relaxed-constexpr",
        ],
        build_directory=str(build),
        verbose=True,
        is_python_module=False,
    )
    print(module)
    print(torch.ops.hpc.fuse_ihc_pre)


if __name__ == "__main__":
    main()
