"""Prefill INT8 all-reduce state scoped to each GroupCoordinator."""

import logging
import os

import torch

logger = logging.getLogger(__name__)
_states = {}


def _max_tokens():
    return int(os.environ.get("METAINFER_GLM53_FUSED_INT8_ALL_REDUCE_MAX_TOKENS", "8192"))


def eligible(group, inp):
    if os.environ.get("METAINFER_GLM53_ENABLE_FUSED_INT8_ALL_REDUCE") != "1":
        return False
    if group.unique_name.split(":", 1)[0] not in ("tp", "moe_tp", "attention_tp"):
        return False
    if group.world_size not in (2, 4, 8):
        return False
    if inp.dtype != torch.bfloat16 or inp.dim() != 2 or inp.shape[-1] != 6144:
        return False
    if not inp.is_cuda or not inp.is_contiguous() or inp.data_ptr() % 16:
        return False
    # Keep the native path during graph capture.
    if torch.cuda.is_current_stream_capturing():
        return False
    size = inp.numel()
    return 16 * 1024 * 1024 <= size * 2 <= _max_tokens() * 6144 * 2 and size % 256 == 0


def run(group, inp):
    assert eligible(group, inp)
    from .int8_all_reduce import Int8AllReduce

    state = _states.get(group.unique_name)
    if state is None:
        state = Int8AllReduce(
            group.device_group, inp.device, max_tokens=_max_tokens(), hidden=6144
        )
        assert state.world == group.world_size
        ok, error = state.self_test()
        # A partial fallback would desynchronize the ranks.
        assert ok, ("INT8 all-reduce self-test failed", group.unique_name, error)
        _states[group.unique_name] = state
        logger.warning(
            "INT8_ALL_REDUCE_GROUP_READY name=%s ranks=%s world=%d local=%d selftest_peak_relative=%g",
            group.unique_name, group.ranks, group.world_size, group.rank_in_group, error,
        )
    assert state.eligible(inp)
    out = state.run(inp)
    if not getattr(state, "_first_call_logged", False):
        logger.warning(
            "INT8_ALL_REDUCE_FIRST_CALL name=%s local=%d shape=%s dtype=%s",
            group.unique_name, group.rank_in_group, tuple(inp.shape), inp.dtype,
        )
        state._first_call_logged = True
    return out
