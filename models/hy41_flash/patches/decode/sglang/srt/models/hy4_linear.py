"""Runtime W8A8 for shared/dense MLPs and large prefill projections."""

import os
from copy import copy
import torch
from sglang.srt.models.hy4_projection import prepare, project


def attach(layer, role, i):
    prec = os.environ.get("METAINFER_HY41_FLASH_PROJECTION_DTYPE", "fp8")
    draft = role.startswith("dfly_")
    enabled = os.getenv("METAINFER_HY41_FLASH_NARROW_GEMM", "1") == "1"
    if role.startswith("latent_"):
        prec = os.environ.get("METAINFER_HY41_FLASH_LATENT", prec)
    if role == "o_proj":
        prec = os.environ.get("METAINFER_HY41_FLASH_OUTPUT", prec)
    if prec == "bf16":
        return
    if prec not in ("fp8",):
        raise ValueError(prec)
    assert type(layer.quant_method).__name__ == "UnquantizedLinearMethod", role
    full = tuple(layer.weight.shape)
    method = copy(layer.quant_method)
    original = method.apply
    minimum = 4096 if role.startswith("latent_") else 1024
    if role.startswith(("dense_", "shared_")):
        minimum = 1
    cached = None
    identity = None

    def packed(w, rows):
        nonlocal identity, cached
        key = (w.data_ptr(), w.device, w.stride())
        if key != identity:
            cached = prepare(w.detach(), prec)
            identity = key
        return cached

    if role.startswith("shared_"):
        method.hy4_packed = packed

    def apply(layer, x, bias=None, **kw):
        nonlocal identity, cached
        w = layer.weight
        if (
            enabled
            and (draft or role in ("q_b_proj", "latent_up"))
            and bias is None
            and not kw
            and isinstance(x, torch.Tensor)
            and x.ndim == 2
            and x.size(0) <= 100
        ):
            from sglang.srt.models.hy4_skinny import skinny

            y = skinny(x, w, role)
            if y is not None:
                return y
        if (
            draft
            or bias is not None
            or kw
            or not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or x.size(0) < minimum
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or w.dtype != torch.bfloat16
            or w.shape != full
            or x.size(1) != w.size(1)
            or (minimum > 1 and torch.cuda.is_current_stream_capturing())
        ):
            return original(layer, x, bias=bias, **kw)
        return project(x.contiguous(), packed(w, x.size(0)), prec)

    method.apply = apply
    layer.quant_method = method
