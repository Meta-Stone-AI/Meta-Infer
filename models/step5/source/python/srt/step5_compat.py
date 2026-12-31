import torch
from typing import Optional
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec,get_schedule,max_speculative_num_draft_tokens
from sglang.srt.layers.moe.mega_moe import _get_mega_moe_symm_buffer, _configure_mega_moe_deep_gemm_num_sms, mega_moe_pre_dispatch
def max_decode_batch_tokens() -> int:
    """The largest token count one decode or verify batch can carry: the
    running-request bound times the widest draft speculative decoding may use,
    so per-batch workspaces sized from it also cover adaptive widening."""
    requests = (
        get_schedule().max_running_requests
        or get_exec().graph.cuda_graph_config.decode.max_bs
        or 1
    )
    return requests * (max_speculative_num_draft_tokens() or 1)
def forward_mega_moe_local_experts(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    group,
    activation_clamp: Optional[float],
) -> torch.Tensor:
    import deep_gemm

    num_tokens, hidden_size = hidden_states.shape
    num_local = experts.num_local_experts
    cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    if num_tokens > cap:
        return torch.cat(
            [
                forward_mega_moe_local_experts(
                    experts,
                    hidden_states[start : start + cap],
                    topk_ids[start : start + cap],
                    topk_weights[start : start + cap],
                    group=group,
                    activation_clamp=activation_clamp,
                )
                for start in range(0, num_tokens, cap)
            ]
        )
    buf = _get_mega_moe_symm_buffer(
        group,
        num_experts=num_local,
        num_max_tokens_per_rank=cap,
        num_topk=topk_ids.shape[1],
        hidden=hidden_size,
        intermediate_hidden=experts.intermediate_size_per_partition,
        mma_type=experts.mega_moe_mma_type,
    )
    mega_moe_pre_dispatch(
        hidden_states,
        topk_ids.to(torch.int32),
        topk_weights.to(torch.float32),
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        quant_group_size=32,
        expert_offset=experts.moe_ep_rank * num_local,
        num_local_experts=num_local,
    )
    y = torch.empty(
        (max(num_tokens, 1), hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        deep_gemm.fp8_fp4_mega_moe(
            y,
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            buf,
            recipe=(1, 1, 32),
            activation="swiglu",
            activation_clamp=activation_clamp,
            fast_math=True,
        )
    return y[:num_tokens]
