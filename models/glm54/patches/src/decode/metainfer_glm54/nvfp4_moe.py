"""Guarded decode direct tile NVFP4 dispatch. Never profile, compile or validate inside capture."""

import ctypes as C
import os, shutil, subprocess, tempfile
from pathlib import Path
import torch

_lib = {}
_seen = {}
_disabled = False
_counts = {}
_CMAX = int(os.getenv("METAINFER_GLM54_NVFP4_MOE_MAX_ROWS", "64"))
_CMIN = int(os.getenv("METAINFER_GLM54_NVFP4_MOE_MIN_ROWS", "2"))
_levels = set(int(i) for i in os.getenv("METAINFER_GLM54_NVFP4_MOE_ROW_LIST", "").split(",") if i)
assert 1 <= _CMIN <= _CMAX <= 64

_group_min = int(os.getenv("METAINFER_GLM54_NVFP4_MOE_GROUP_MIN_ROWS", "20"))
assert 1 <= _group_min <= 65

_flags = {
    "pair": ["-DTRIM", "-DPAIR"],
    "pairhint": ["-DTRIM", "-DPAIR", "-DHINT"],
    "pq": ["-DTRIM", "-DPAIR", "-DQWARP"],
    "pl": ["-DTRIM", "-DPAIR", "-DLOOP"],
    "pql": ["-DTRIM", "-DPAIR", "-DQWARP", "-DLOOP"],
    "qwarp": ["-DTRIM", "-DQWARP"],
    "ql": ["-DTRIM", "-DLOOP", "-DQWARP"],
    "qa": ["-DTRIM", "-DQWARP", "-DASYNC"],
    "base": [],
    "trim": ["-DTRIM"],
    "loop": ["-DTRIM", "-DLOOP"],
    "pad": ["-DTRIM", "-DPAD"],
    "wide": ["-DTRIM", "-DFC2WARPS=16"],
    "narrow": ["-DTRIM", "-DFC2WARPS=4"],
    "async": ["-DTRIM", "-DASYNC"],
    "mixed": ["-DTRIM", "-DLOOP", "-DPAD", "-DASYNC"],
}
_variant = os.getenv("METAINFER_GLM54_NVFP4_MOE_VARIANT_MODE", "base")
_minv = int(os.getenv("METAINFER_GLM54_NVFP4_MOE_VARIANT_MIN_ROWS", "20"))


def _pick(m):
    if m < _group_min:
        return "direct"
    if m < _minv or _variant not in _flags:
        return "base"
    return _variant


def _load(m):
    grouped = m >= _group_min
    which = _pick(m)
    global _lib
    if which not in _lib:
        with tempfile.TemporaryDirectory() as d:
            so = Path(d) / "w4.so"
            nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
            subprocess.run(
                [
                    nvcc,
                    *_flags.get(which, []),
                    *(["-DGROUPED", "-DGROUP2"] if grouped else []),
                    "-DNATIVE",
                    "-DTILE",
                    "-DSERVICE",
                    "-gencode=arch=compute_120a,code=sm_120a",
                    "-std=c++17",
                    "-O3",
                    "--shared",
                    "-Xcompiler=-fPIC",
                    "-lineinfo",
                    str(Path(__file__).resolve().with_name("nvfp4_moe.cu")),
                    "-o",
                    str(so),
                ],
                check=True,
            )
            lib = C.CDLL(str(so))
            lib.launch.argtypes = [C.c_void_p] + [C.c_int] * 4 + [C.c_void_p] * 14
            lib.launch.restype = C.c_int
            _lib[which] = lib
    return _lib[which]


def _run(x, ids, rw, w1, w2, scales, out):
    m = x.shape[0]
    q1, s1, a1, q2, s2, a2 = scales
    xq = x.new_empty((m, 3456), dtype=torch.uint8)
    grouped = m >= _group_min
    tmp = x.new_empty((m * 8 * 144 + (8192 + m * 8 * 6144 * 2 if grouped else 0),), dtype=torch.uint8)
    err = _lib[_pick(m)].launch(
        torch.cuda.current_stream().cuda_stream,
        m,
        4 if grouped else 8,
        31,
        7,
        *(t.data_ptr() for t in (x, ids, rw, w1, s1, w2, s2, a1, a2, q1, q2, xq, tmp, out)),
    )
    if err:
        raise RuntimeError(f"W4T launch failed {err}")
    return out


def apply(policy, x, ids, rw, w1, w2, scales, out, fn, activation, tp_rank):
    global _disabled
    m = x.shape[0]
    if (
        _disabled
        or policy not in ("verified", "check")
        or not _CMIN <= m <= _CMAX
        or (_levels and m not in _levels)
    ):
        return None
    q1, s1, a1, q2, s2, a2 = scales
    if (
        q1.numel() != 1
        or q2.numel() != 1
        or a1.numel() != 256
        or a2.numel() != 256
        or s1.numel() != 12582912
        or s2.numel() != 6291456
        or s1.dtype != torch.int32
        or s2.dtype != torch.int32
        or not all(t.dtype == torch.float32 for t in (q1, q2, a1, a2, rw))
        or tuple(rw.shape) != (m, 8)
        or tuple(ids.shape) != (m, 8)
        or tuple(out.shape) != (m, 6144)
        or not all(t.device == x.device and t.is_contiguous() for t in [x, rw, ids, w1, w2, out, *scales])
    ):
        return None
    key = (m, w1.data_ptr(), w2.data_ptr(), s1.data_ptr(), s2.data_ptr())
    ids = ids.to(torch.int)
    if key not in _seen:
        if torch.cuda.is_current_stream_capturing():
            # This graph may never execute the candidate without a successful pre-capture audit.
            if ("miss", m) not in _counts:
                print(f"GLM54 W4T capture without prior check M={m}, using FlashInfer", flush=True)
                _counts["miss", m] = True
            return None
        try:
            _load(m)
        except (OSError, subprocess.CalledProcessError) as error:
            _disabled = True
            print(f"GLM54 W4T build unavailable, using FlashInfer: {error}", flush=True)
            return None
        n = _counts.get(m, 0) + 1
        _counts[m] = n
        # Each shape of every physical layer gets a private RNG test and a real warmup input.
        # No shared buffers or external pointer to the original model output are used here.
        g = torch.Generator(device=x.device).manual_seed(542000 + m * 1000 + n)
        test = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=g)
        ti = (
            torch.randn((m, 256), device=x.device, dtype=torch.float32, generator=g)
            .topk(8)
            .indices.int()
            .contiguous()
        )
        tr = torch.randn((m, 8), device=x.device, dtype=torch.float32, generator=g).softmax(-1)
        checks = []
        for xx, ii, rr in ((test, ti, tr), (x, ids, rw)):
            ref = fn(
                output=torch.empty_like(x),
                input=xx,
                input_sf=None,
                token_selected_experts=ii,
                token_final_scales=rr,
                fc1_expert_weights=w1,
                fc2_expert_weights=w2,
                output_dtype=torch.bfloat16,
                quant_scales=scales,
                ep_size=1,
                ep_rank=0,
                tp_size=8,
                tp_rank=tp_rank,
                tune_max_num_tokens=1 << (m - 1).bit_length(),
                activation_type=activation,
                enable_alltoall=False,
                use_fused_finalize=False,
            )[0]
            val = _run(xx, ii, rr, w1, w2, scales, torch.empty_like(x))
            checks.extend(
                (
                    (val.view(torch.int16) != ref.view(torch.int16)).sum().float(),
                    ref.float().abs().max(),
                    (ref.float() - val.float()).abs().max(),
                    (torch.isfinite(ref) & torch.isfinite(val)).all().float(),
                )
            )
        r = torch.stack(checks).tolist()
        ok = r[0] == r[4] == 0 and r[3] == r[7] == 1 and r[1] > 0
        _seen[key] = ok
        passed = _counts.get(("ok", m), 0) + int(ok)
        _counts["ok", m] = passed
        if n == 1 or not ok or n % 32 == 0 or n in (102, 103, 104):
            print(
                f"GLM54 W4T rank={tp_rank} M={m} n={n} passed={passed} exact={ok} diff_test={r[0]} diff_warm={r[4]} max={max(r[2], r[6]):.7g} policy={policy} grouped={m >= _group_min} variant={_pick(m)}",
                flush=True,
            )
        # First call always returns the stock output, including verified mode.
        return None
    if policy == "verified" and _seen[key]:
        return _run(x, ids, rw, w1, w2, scales, out)
    return None
