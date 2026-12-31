"""One-worker-pair comparison of three Prefill-only precision changes."""

import logging
import os
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

import torch
import torch.nn.functional as F

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

USE_FUSED_SHARED = os.environ.get("METAINFER_HY4_ENABLE_FUSED_SHARED_ACTIVATION_FP8") == "1"
LOG = logging.getLogger(__name__)
_seen_paths = set()

def mark_path(name):
    if name not in _seen_paths:
        _seen_paths.add(name)
        LOG.info("HY4 alignment path engaged: %s", name)

CONTROL = os.environ.get("METAINFER_HY4_PREFILL_ALIGNMENT_CONTROL_FILE")
_COMBINATION = frozenset(("proj", "shared", "rs"))
_EXTRA = ("qproj", "qdirect", "kv", "shared-rs", "indexer")
FLAGS = {name: frozenset((name,)) for name in _COMBINATION}
FLAGS.update(base=frozenset(), all=_COMBINATION, full=_COMBINATION.union(_EXTRA))
FLAGS.update({name: _COMBINATION.union((name,)) for name in _EXTRA})
FLAGS["all-gate"] = _COMBINATION.union(("gate",))
ARM = ContextVar("hy4_prefill_alignment", default=FLAGS["base"])


def select_arm(forward):
    @wraps(forward)
    def selected(model, input_ids, positions, forward_batch, *args, **kwargs):
        arm = FLAGS["base"]
        if CONTROL and forward_batch.forward_mode.is_extend_without_speculative():
            arm = FLAGS[Path(CONTROL).read_text().strip()]
        token = ARM.set(arm)
        try:
            return forward(model, input_ids, positions, forward_batch, *args, **kwargs)
        finally:
            ARM.reset(token)
    return selected


def quantize_weight(weight):
    codes, scales = sglang_per_token_quant_fp8(weight.contiguous())
    return codes.t(), scales


def fp8_linear(x, packed):
    weight, scale = packed
    return apply_fp8_linear(x.contiguous(), weight, scale, use_per_token_if_dynamic=True)


class PrefillProjection(UnquantizedLinearMethod):
    def __init__(self, name='proj'):
        super().__init__()
        self.name = name

    def apply(self, layer, x, bias=None):
        if self.name not in ARM.get() or x.dim() != 2 or x.shape[0] < 128 or x.dtype != torch.bfloat16 or bias is not None:
            return super().apply(layer, x, bias=bias)
        packed = getattr(layer, "_hy4_alignment_fp8", None)
        if packed is None:
            packed = layer._hy4_alignment_fp8 = quantize_weight(layer.weight)
            LOG.info("HY4 alignment %s engaged: weight=%s rows=%d", self.name, tuple(layer.weight.shape), len(x))
        return fp8_linear(x, packed)


def shared_forward(mlp, hidden_states, gate_up, down):
    if 'shared' not in ARM.get() or hidden_states.shape[0] < 128:
        return F.linear(mlp.shared_experts.act_fn(F.linear(hidden_states, gate_up)), down)
    packed = getattr(mlp, "_hy4_alignment_shared_fp8", None)
    if packed is None:
        packed = mlp._hy4_alignment_shared_fp8 = quantize_weight(gate_up), quantize_weight(down)
        LOG.info("HY4 alignment shared engaged: layer=%d rows=%d", mlp.layer_id, len(hidden_states))
    if USE_FUSED_SHARED:
        from metainfer_kernels.quantization.silu_fp8 import silu_and_mul_quantize_fp8
        mark_path("combo shared FP8 fusion")
        q, scale = silu_and_mul_quantize_fp8(fp8_linear(hidden_states, packed[0]))
        return apply_fp8_linear(q, *packed[1], input_scale=scale, pre_quant_output_dtype=torch.bfloat16)
    return fp8_linear(mlp.shared_experts.act_fn(fp8_linear(hidden_states, packed[0])), packed[1])
