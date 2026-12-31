"""DSpark target verification on a CP-configured single TP8 host.

CP is strictly prefill-only. No new sharding is introduced in the target.
Use the updated GPU indptr, not Python lengths or capture-time start offsets.
Verify history remains read-only until the existing DSpark commit runs.
"""

import torch
import triton
import triton.language as tl


def check_backend(attn, batch, layout, parallel, bs):
    from sglang.srt import dsv41_verify_plan
    from sglang.srt.layers.cp.utils import is_cp_active

    mode = getattr(batch, "forward_mode", None)
    actual = getattr(batch, "actual_forward_mode", None) or mode
    spec = getattr(batch, "spec_info", None)
    if not (
        dsv41_verify_plan.MODE in (1, 2)
        and mode is not None
        and mode.is_target_verify()
        and actual.is_target_verify()
        and not is_cp_active(batch)
        and getattr(batch, "attn_cp_metadata", None) is None
        and parallel.attn_cp_size == parallel.tp_size == 8
        and parallel.dp_size == parallel.attn_dp_size == parallel.pp_size == 1
        and parallel.moe_ep_size == 4
        and not attn.is_draft_runner
        and attn.present_ratios == (1, 2)
        and not attn.has_c4
        and not attn.has_c128
        and not attn.online_c128_mtp.enabled()
        and attn.token_to_kv_pool.request_window is None
        and attn.speculative_num_draft_tokens == 6
        and getattr(spec, "draft_token_num", 0) == 6
        and 1 <= layout.bs <= bs <= 64
        and bs <= layout.graph_num_tokens <= 384
    ):
        raise NotImplementedError(
            "Unsupported DSpark target geometry for prefill CP8: "
            f"mode={mode} actual={actual} cp_active={is_cp_active(batch)} "
            f"cp_metadata={getattr(batch, 'attn_cp_metadata', None) is not None} "
            f"ratios={attn.present_ratios} bs={bs}/{layout.bs} rows={layout.graph_num_tokens}"
        )
    if layout.bs == 64 and layout.total_verify_tokens is not None:
        # When a graph has no spare slot, a surplus must not extend the
        # last request. The planner uses the full 384-row tier at BS64.
        assert layout.total_verify_tokens == layout.graph_num_tokens


@triton.jit
def _rows(PTR, OUT, B: tl.constexpr, N: tl.constexpr):
    # The exclusive ends specify the first row following each request.
    # For token t count ends <= t. Repeated ends represent empty slots.
    slot = tl.arange(0, 64)
    end = tl.load(PTR + 1 + slot, mask=slot < B, other=2147483647)
    t = tl.program_id(0) * 16 + tl.arange(0, 16)
    owner = tl.sum((t[:, None] >= end[None, :]).to(tl.int32), 1)
    # A capped layout can leave trailing graph padding. Its dummy inputs
    # have no live output locations. Keep all addressing in bounds.
    owner = tl.minimum(owner, B - 1)
    tl.store(OUT + t, owner, mask=t < N)


def geometry(ptr, n, b):
    assert ptr.ndim == 1 and ptr.is_contiguous() and ptr.shape[0] == b + 1
    assert 1 <= b <= 64 and b <= n <= 384
    assert ptr.dtype in (torch.int32, torch.int64)
    if ptr.is_cuda:
        idx = ptr.new_empty((n,), dtype=torch.int32)
        _rows[(triton.cdiv(n, 16),)](ptr, idx, b, n, num_warps=2)
    else:
        idx = torch.searchsorted(ptr[1:], torch.arange(n, dtype=ptr.dtype), right=True).clamp_max(b - 1)
    return idx, ptr[:-1]


def mapping(batch, n):
    layout = getattr(batch, "ragged_verify_layout", None)
    if layout is None:
        layout = getattr(getattr(batch, "spec_info", None), "ragged_verify_layout", None)
    if layout is None:
        return None
    assert batch.forward_mode.is_target_verify() and getattr(batch, "attn_cp_metadata", None) is None
    if n is not None:
        assert layout.graph_num_tokens == n
    assert batch.req_pool_indices.numel() == layout.bs
    return geometry(layout.qo_indptr_device, layout.graph_num_tokens, layout.bs)
