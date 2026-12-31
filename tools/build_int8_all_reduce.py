#!/usr/bin/env python3
"""Compile the INT8 all-reduce library ahead of time with the runtime JIT flags."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels" / "communication"))

from int8_all_reduce import _build_ext


def main():
    ext = _build_ext(verbose=True)
    if ext.buffer_bytes(8192) <= 0 or not callable(ext.all_reduce_int8_g128):
        raise RuntimeError("Invalid INT8 all-reduce extension")
    print("Built", ext.__file__, flush=True)


if __name__ == "__main__":
    main()
