"""Helpers for opt-in eager HY4 Prefill experiments."""

import logging

import torch

from sglang.srt.models.hy4_prefill_alignment import ARM, shared_forward, mark_path

LOG = logging.getLogger(__name__)
_Q_OWNER = object()


def make_direct_q(q_nope, weight):
    if (not q_nope.is_cuda or q_nope.dtype != torch.bfloat16
            or weight.dtype != q_nope.dtype or q_nope.shape[0] < 768
            or q_nope.shape[1:] != (64, 192) or weight.shape != (64, 192, 512)
            or torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing()):
        return None
    packed = q_nope.new_empty((q_nope.shape[0], 64, 576))
    torch.bmm(q_nope.transpose(0, 1), weight, out=packed[..., :512].transpose(0, 1))
    mark_path("qdirect-write")
    return packed


def finish_direct_q(packed, rope):
    packed[..., 512:].copy_(rope)
    nope = packed[..., :512]
    nope._hy4_packed_query = (_Q_OWNER, packed)
    return nope, packed[..., 512:]


def reuse_direct_q(nope, rope):
    owner = getattr(nope, "_hy4_packed_query", None)
    if owner is None or owner[0] is not _Q_OWNER:
        return None
    packed = owner[1]
    if (nope.shape != packed[..., :512].shape or rope.shape != packed[..., 512:].shape
            or nope.stride() != packed.stride() or rope.stride() != packed.stride()
            or nope.data_ptr() != packed.data_ptr()
            or rope.data_ptr() != packed.data_ptr() + 512 * packed.element_size()):
        return None
    mark_path("qdirect-reuse")
    return packed


def packed_kv_eligible(backend, attention, batch, nope, rope, *, defer):
    return (
        "kv" in ARM.get() and not defer and rope is not None
        and getattr(attention, "learnable_sink_param", None) is not None
        and not attention._kv_cache_saved_early
        and not getattr(backend, "use_mha", True)
        and getattr(backend, "hyv4_flashinfer_prefill", False)
        and getattr(backend, "kv_cache_dim", None) == 432
        and getattr(backend, "attn_dcp_size", None) == 1
        and backend.dsa_prefill_impl == "triton"
        and batch.forward_mode.is_extend_without_speculative()
        and nope.dtype == rope.dtype == torch.bfloat16
        and nope.shape[-1] == 512 and rope.shape[-1] == 64
        and nope.is_cuda and not torch.cuda.is_current_stream_capturing()
    )


def start_shared_for_scatter(payload):
    from sglang.srt.runtime_context import get_stream

    mlp, hidden, gate_up, down = payload
    current = torch.cuda.current_stream(hidden.device)
    stream = get_stream("hy4_align_shared_rs")
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        hidden.record_stream(stream)
        shared = shared_forward(mlp, hidden, gate_up, down)
    return current, stream, shared


def finish_shared_after_scatter(current, stream, shared, local):
    current.wait_stream(stream)
    shared.record_stream(current)
    mark_path("shared-rs-join")
    return local + shared
