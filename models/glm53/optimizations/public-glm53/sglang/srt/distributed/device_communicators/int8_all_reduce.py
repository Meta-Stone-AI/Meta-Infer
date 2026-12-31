"""Two-stage INT8 all-reduce for large tensor-parallel payloads.

The CUDA extension has a distinct private name so it can share a directory
with this module. Prefer the prebuilt extension and compile the colocated
source only when no binary is installed.

The two-stage pull exchanges INT8 values and scales over PCIe. Quantization
and synchronization add overhead, so the payload size at which this approach
outperforms NCCL depends on the interconnect and workload.

Set METAINFER_ENABLE_INT8_ALL_REDUCE=0 to fall back to NCCL, or
METAINFER_INT8_ALL_REDUCE_ENABLE_SELF_TEST=0 to skip the init-time correctness check (not recommended).
"""

from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
import logging
import os
import sys

import torch

logger = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))

_EXTENSION = "_metainfer_int8_all_reduce"
_SO_DIRS = [
    os.environ.get("METAINFER_INT8_ALL_REDUCE_LIB_DIR", ""),
    "/opt/meta-infer/lib/int8_all_reduce",
    os.path.join(_HERE, "_int8_all_reduce_build"),
    _HERE,
]
_EXT = None
_SUPPORTED_WORLD = (2, 4, 8)


def _import_ext():
    """Avoid loading a second copy of the registered operators in this process."""
    ext = sys.modules.get(_EXTENSION)
    if ext is not None and hasattr(ext, "buffer_bytes"):
        return ext
    for directory in _SO_DIRS:
        if not directory:
            continue
        if any(os.path.isfile(os.path.join(directory, _EXTENSION + s)) for s in EXTENSION_SUFFIXES):
            sys.path.insert(0, directory)
            try:
                return import_module(_EXTENSION)
            finally:
                sys.path.remove(directory)
    return None


def _build_ext(*, verbose=False):
    """Build the same extension and compiler flags for image builds and JIT."""
    from torch.utils.cpp_extension import load

    src = os.path.join(_HERE, "int8_all_reduce.cu")
    if not os.path.exists(src):
        raise ImportError(f"kernel source not found next to the wrapper: {src}")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
    build_dir = os.environ.get("METAINFER_INT8_ALL_REDUCE_BUILD_DIR") or os.path.join(
        _HERE, "_int8_all_reduce_build"
    )
    os.makedirs(build_dir, exist_ok=True)
    logger.info("Building INT8 all-reduce from %s in %s", src, build_dir)
    return load(
        name=_EXTENSION,
        sources=[src],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=verbose,
        build_directory=build_dir,
    )


def _load_ext():
    global _EXT
    if _EXT is None:
        ext = _import_ext()
        if ext is None:
            ext = _build_ext()
        if not hasattr(ext, "buffer_bytes"):
            raise ImportError(f"Invalid INT8 all-reduce extension: {ext.__file__}")
        # cpp_extension.load may bypass the standard module cache on JIT.
        sys.modules.setdefault(_EXTENSION, ext)
        _EXT = ext
        logger.info("INT8 all-reduce loaded from %s", ext.__file__)
    return _EXT


# The unscaled kernel is a timing control and has no dispatcher schema.
_VARIANTS = {
    "g16": "all_reduce_int8",
    "g32": "all_reduce_int8_g32",
    "g64": "all_reduce_int8_g64",
    "g128": "all_reduce_int8_g128",
    "b": "all_reduce_int8_batched",
    "bp": "all_reduce_int8_batched_plain",
    "ns": "all_reduce_int8_no_scale_benchmark",
}


def _resolve_variant(ext, variant):
    return getattr(ext, _VARIANTS.get(variant, _VARIANTS["g16"]))


_HIDDEN_DEFAULT = 6144


def default_hidden() -> int:
    """Hidden size this wrapper is configured for (explicit, not inferred)."""
    return int(os.environ.get("METAINFER_INT8_ALL_REDUCE_HIDDEN_SIZE", str(_HIDDEN_DEFAULT)))


class Int8AllReduce:
    def __init__(self, group, device, max_tokens: int = 8192, hidden: int = 6144):
        self.hidden = int(hidden)
        self.world = None
        ext = _load_ext()
        import torch.distributed._symmetric_memory as symm

        self.ext = ext
        self.device = device
        self.maxn = int(max_tokens) * int(hidden)
        nbytes = int(ext.buffer_bytes(self.maxn))
        self.buf = symm.empty(nbytes, dtype=torch.uint8, device=device)
        h = symm.rendezvous(self.buf, group=group)
        self.bases = torch.tensor(h.buffer_ptrs, dtype=torch.int64, device=device)
        self.world = int(self.bases.numel())
        if self.world not in _SUPPORTED_WORLD:
            # Fail here, while the caller's init is still inside its try/except: the
            # kernel would otherwise raise inside the first collective instead, where
            # nothing catches it and the server dies with SIGQUIT.
            _supported = "/".join(str(w) for w in _SUPPORTED_WORLD)
            raise RuntimeError(
                "INT8 all-reduce supports only world sizes %s, got %d (use TP%s, or set "
                "METAINFER_ENABLE_INT8_ALL_REDUCE=0 to fall back to NCCL)"
                % (_supported, self.world, _supported)
            )
        _sig = int(getattr(ext, "signal_bytes", lambda: 4096)())
        self.buf[:_sig].view(torch.int32).zero_()  # signal region (Signal struct)
        self.rank = int(h.rank)
        torch.cuda.synchronize()
        # Rendezvous maps peer buffers before their signal regions are zeroed.
        # A fast rank must not publish flags that a late rank can still erase.
        # This is initialization-only; the steady-state collective is unchanged.
        torch.distributed.barrier(group=group, device_ids=[self.buf.device.index])
        logger.warning(
            f"INT8_ALL_REDUCE_READY hidden={self.hidden} world={self.world} maxn={self.maxn} "
            f"buffer={nbytes/1e6:.1f}MB/rank rank={self.rank}"
        )

    def eligible(self, inp: torch.Tensor) -> bool:
        if inp.dtype != torch.bfloat16 or not inp.is_contiguous():
            return False
        if inp.dim() != 2 or inp.shape[-1] != self.hidden:
            # explicit shape contract: a mismatch means a different model/config,
            # which must fall back rather than silently use mis-sized buffers
            raise ValueError(
                "INT8_ALL_REDUCE_SHAPE_MISMATCH shape=%s expected hidden=%d"
                % (tuple(inp.shape), self.hidden)
            )
        n = inp.numel()
        return 0 < n <= self.maxn and n % 256 == 0 and inp.data_ptr() % 16 == 0

    def run(self, inp: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(inp)
        self.run_into(inp, out)
        return out

    def self_test(self, tokens: int = 64, tol: float = 0.02):
        """One verified all-reduce at init: catches a broken .so / wrong world size.

        Deterministic inputs on every rank, so the reference is inp * world.
        Returns (ok, rel_err); never raises.
        """
        try:
            n = int(tokens) * int(self.hidden)
            base = (torch.arange(n, dtype=torch.float32, device=self.device) % 977.0) / 977.0
            inp = base.to(torch.bfloat16).reshape(int(tokens), int(self.hidden))
            out = self.run(inp)
            ref = inp.to(torch.float32) * int(self.world)
            got = out.to(torch.float32)
            err = (got - ref).abs().max().item() / (ref.abs().max().item() + 1e-9)
            ok = err <= tol
            logger.warning(
                "INT8_ALL_REDUCE_SELFTEST world=%d tokens=%d rel_err=%.5f -> %s"
                % (self.world, tokens, err, "PASS" if ok else "FAIL")
            )
            return ok, err
        except Exception as e:  # noqa: BLE001
            logger.error("INT8_ALL_REDUCE_SELFTEST raised: %r" % (e,))
            return False, float("nan")

    def run_into(self, inp: torch.Tensor, out: torch.Tensor) -> None:
        """All-reduce into the caller-owned contiguous output buffer."""
        variant = os.environ.get("METAINFER_INT8_ALL_REDUCE_VARIANT", "g128")
        fn = _resolve_variant(self.ext, variant)
        fn(self.bases, inp, out, self.rank, inp.numel(), self.maxn, 3)
