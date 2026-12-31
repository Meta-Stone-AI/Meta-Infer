from pathlib import Path
import torch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@cache_once
def _module():
    args = make_cpp_args(torch.bfloat16)
    return load_jit(
        "metainfer_glm54_silu_quantize_fp8",
        *args,
        cuda_files=[str(Path(__file__).resolve().with_suffix(".cuh"))],
        cuda_wrappers=[("run", f"silu_quantize_fp8<{args}>")],
    )


def fused(x):
    assert x.ndim == 2 and x.shape[1] == 512 and x.dtype == torch.bfloat16 and x.is_contiguous()
    q = x.new_empty((x.shape[0], 256), dtype=torch.float8_e4m3fn)
    s = x.new_empty((x.shape[0], 1), dtype=torch.float32)
    _module().run(x, q, s)
    return q, s


_checked = set()
_reported = False


def apply(layer, x, check):
    global _reported
    q, s = fused(x)
    if not _reported:
        print(f"GLM54 D shared SiLU FP8 active rows={x.shape[0]}", flush=True)
        _reported = True
    if (
        check
        and len(_checked) < 8
        and x.shape[0] not in _checked
        and not torch.cuda.is_current_stream_capturing()
    ):
        from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

        a, b = sglang_per_token_quant_fp8(layer.act_fn(x))
        qdiff = (q.view(torch.uint8) != a.view(torch.uint8)).sum().item()
        sdiff = (s.view(torch.int32) != b.view(torch.int32)).sum().item()
        print(f"GLM54 D shared check rows={x.shape[0]} qdiff={qdiff} sdiff={sdiff}", flush=True)
        if qdiff or sdiff:
            raise RuntimeError("GLM54 shared activation mismatch")
        _checked.add(x.shape[0])
    return layer.down_proj((q, s))[0]
