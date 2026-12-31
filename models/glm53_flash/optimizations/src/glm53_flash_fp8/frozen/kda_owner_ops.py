# Modified by the Meta-Infer authors for SM120 inference. See NOTICE.
# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The communication a boundary runs: the attention input, the FFN input and the
FFN output's way back, over attention TP, DP and CP."""

from typing import Callable, List, Optional, Tuple, Union

import torch

from sglang.srt.distributed import (
    GroupCoordinator,
    attention_tensor_model_parallel_all_reduce,
    attention_tensor_model_parallel_quant_all_reduce,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_quant_all_reduce,
)
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.layers.cp.utils import (
    cp_gather_full_sequence_states,
    cp_shard_hidden_states,
)
from sglang.srt.layers.dp_attention import (
    attn_cp_reduce_scatter_tensor,
    attn_tp_all_gather_into_tensor,
    attn_tp_reduce_scatter_tensor,
    dp_gather_partial,
    dp_gather_replicate,
    dp_reduce_scatter_tensor,
    dp_scatter,
    get_dp_global_num_tokens,
    get_global_dp_buffer,
    get_local_dp_buffer,
    get_moe_cp_rank,
    is_allocation_symmetric,
    moe_cp_all_gather_into_tensor,
)
from sglang.srt.layers.layer_boundary.adapters.attention import (
    attn_tp_gather,
    attn_tp_slice,
)
from sglang.srt.layers.layer_boundary.layout import (
    Layout,
    SumGroup,
    TokenAxis,
    _cp_shard_token_rows,
    _sum_group,
    moe_cp_gathered_rows,
)
from sglang.srt.layers.layer_boundary.residual import ResidualUpdate
from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
from sglang.srt.layers.moe.utils import sum_post_experts_output
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_exec, get_parallel


def tp_reduce_scatter(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Complete a TP sum onto each rank's token slice."""
    parallel = get_parallel()
    if hidden_states.shape[0] == 0:
        return hidden_states, hidden_states
    assert hidden_states.shape[0] % parallel.tp_size == 0, (
        f"Expected total tokens {hidden_states.shape[0]} % tp_size {parallel.tp_size} to be 0"
    )
    local_tokens = hidden_states.shape[0] // parallel.tp_size
    output = hidden_states.new_empty(local_tokens, *hidden_states.shape[1:])
    parallel.tp_group.reduce_scatter_tensor(output, hidden_states)
    if residual is not None:
        residual = residual.tensor_split(parallel.tp_size)[parallel.tp_rank]
    return output, residual


def tp_slice(hidden_states, residual):
    """The rows reduce-scatter would return, when the sum is already complete."""
    parallel = get_parallel()
    hidden_states = hidden_states.tensor_split(parallel.tp_size)[
        parallel.tp_rank
    ].clone()
    if residual is not None:
        residual = residual.tensor_split(parallel.tp_size)[parallel.tp_rank]
    return hidden_states, residual


class GatheredInput:
    """A stage input its read already gathered over attention TP, which the
    entry's gather then passes on as it is."""

    __slots__ = ("value",)

    def __init__(self, value: torch.Tensor):
        self.value = value


def attn_tp_gather_input(
    hidden_states: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    forward_batch: ForwardBatch,
    gather: Optional[Callable] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Gather a stage input from this rank's attention-TP slice of the rows,
    trying the stage's ``gather`` first for a single tensor (see
    attn_tp_gather_with); an input its read already gathered (GatheredInput)
    passes through."""
    if isinstance(hidden_states, GatheredInput):
        return hidden_states.value
    parallel = get_parallel()
    if isinstance(hidden_states, tuple):
        gathered_hidden_states = []
        for local_hidden_states in hidden_states:
            with use_symmetric_memory(
                parallel.tp_group,
                disabled=not is_allocation_symmetric(),
            ):
                output = torch.empty(
                    (
                        local_hidden_states.shape[0] * parallel.attn_tp_size,
                        *local_hidden_states.shape[1:],
                    ),
                    dtype=local_hidden_states.dtype,
                    device=local_hidden_states.device,
                )
            attn_tp_all_gather_into_tensor(
                output,
                local_hidden_states,
            )
            gathered_hidden_states.append(output)
        return tuple(gathered_hidden_states)

    return attn_tp_gather_with(hidden_states, gather)


def attn_tp_reduce_scatter(
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    parallel = get_parallel()
    local_hidden_states = hidden_states.tensor_split(parallel.attn_tp_size)[
        parallel.attn_tp_rank
    ]
    attn_tp_reduce_scatter_tensor(local_hidden_states, hidden_states)
    return local_hidden_states


def attn_cp_interleave_reduce_scatter(hidden_states: torch.Tensor):
    """Sum rank-major output onto each rank's equal, padded interleave shard."""
    cp_size = get_parallel().attn_cp_size
    cp_rank = get_parallel().attn_cp_rank
    input_hidden_states = hidden_states
    hidden_states = hidden_states.tensor_split(cp_size)[cp_rank]
    attn_cp_reduce_scatter_tensor(hidden_states, input_hidden_states)
    return hidden_states


def moe_cp_gather(
    hidden_states: torch.Tensor, rows: List[int], moe_cp_size: int
) -> torch.Tensor:
    # Zigzag split can produce unequal token counts across CP ranks
    # (when seq_len % (cp_size * 2) != 0). NCCL allgather requires
    # equal input sizes, so pad to the max per-rank token count.
    max_tokens = max(rows)
    pad_size = max_tokens - hidden_states.shape[0]
    if pad_size > 0:
        hidden_states = torch.nn.functional.pad(hidden_states, [0, 0, 0, pad_size])

    output = torch.empty(
        (max_tokens * moe_cp_size, hidden_states.shape[1]),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    moe_cp_all_gather_into_tensor(output, hidden_states)
    return output


def cp_gather_in_token_order(
    hidden_states: torch.Tensor, forward_batch: ForwardBatch
) -> torch.Tensor:
    """This rank's CP shard to the whole sequence in token order, without the
    shards' padding."""
    return cp_gather_full_sequence_states(hidden_states, forward_batch)


def cp_take_back_in_token_order(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    group: Optional[SumGroup],
):
    """The whole sequence in token order back to this rank's CP shard,
    completing the sum it owes over ``group`` first."""
    if group is not None:
        hidden_states = _sum_group(group).all_reduce(hidden_states)
    return cp_shard_hidden_states(hidden_states, forward_batch), residual


def attn_tp_all_reduce(
    hidden_states: torch.Tensor, forward_batch: ForwardBatch, may_quantize: bool = True
) -> torch.Tensor:
    if (
        may_quantize
        and not forward_batch.forward_mode.is_decode_or_idle()
        and get_exec().comm.enable_quant_communications
    ):
        return attention_tensor_model_parallel_quant_all_reduce(hidden_states)
    return attention_tensor_model_parallel_all_reduce(hidden_states)


def sum_output(
    hidden_states: torch.Tensor,
    group: SumGroup,
    forward_batch: ForwardBatch,
    *,
    may_quantize: bool,
) -> torch.Tensor:
    """Complete the sum an output owes over ``group`` on the rows it is on."""
    parallel = get_parallel()
    if group is SumGroup.ATTN_TP:
        if parallel.attn_tp_size == 1:
            return hidden_states
        return attn_tp_all_reduce(hidden_states, forward_batch, may_quantize)
    if group is SumGroup.TP:
        if parallel.tp_size == 1:
            return hidden_states
        if (
            may_quantize
            and not forward_batch.forward_mode.is_decode_or_idle()
            and get_exec().comm.enable_quant_communications
        ):
            return tensor_model_parallel_quant_all_reduce(hidden_states)
        return tensor_model_parallel_all_reduce(hidden_states)
    if group is SumGroup.MOE_OUTPUT:
        return sum_post_experts_output(hidden_states)
    raise ValueError(f"unsupported output sum group: {group!r}")


def dp_gather(
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    cp_shard_counts: Optional[List[int]] = None,
) -> torch.Tensor:
    global_hidden_states = get_global_dp_buffer(get_parallel().tp_group)
    dp_gather_replicate(
        global_hidden_states, hidden_states, forward_batch, cp_shard_counts
    )
    return global_hidden_states


def dp_gather_sum(
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    cp_shard_counts: Optional[List[int]] = None,
) -> torch.Tensor:
    global_hidden_states = get_global_dp_buffer(get_parallel().tp_group)
    dp_gather_partial(
        global_hidden_states, hidden_states, forward_batch, cp_shard_counts
    )
    return global_hidden_states


def move_rows(
    hidden_states: torch.Tensor,
    rows: Layout,
    to: Layout,
    forward_batch: ForwardBatch,
) -> torch.Tensor:
    """A complete value from the rows it is on to ``to``: gathered over the
    token axes ``to`` does not shard (attention TP, then attention DP), or cut to
    this rank's share of those it does (attention DP, then attention TP)."""
    gathered, cut = rows.sharded - to.sharded, to.sharded - rows.sharded
    if (gathered and cut) or TokenAxis.ATTN_CP in gathered | cut:
        raise NotImplementedError(f"{rows=} {to=}")
    if TokenAxis.ATTN_TP in gathered:
        hidden_states = attn_tp_gather(hidden_states)
    if TokenAxis.ATTN_DP in gathered:
        hidden_states = dp_gather(hidden_states, forward_batch)
    if TokenAxis.ATTN_DP in cut:
        hidden_states = to_dp_local(_dp_scatter_step, forward_batch, hidden_states)
    if TokenAxis.ATTN_TP in cut:
        parallel = get_parallel()
        hidden_states = hidden_states.tensor_split(parallel.attn_tp_size)[
            parallel.attn_tp_rank
        ]
    return hidden_states


def _dp_scatter_group() -> GroupCoordinator:
    parallel = get_parallel()
    if parallel.tp_size == parallel.attn_dp_size:
        return parallel.tp_group
    return parallel.attn_tp_group


def dp_reduce_scatterv(
    local_hidden_states: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
) -> None:
    get_parallel().tp_group.reduce_scatterv(
        hidden_states,
        output=local_hidden_states,
        sizes=get_dp_global_num_tokens(),
    )


def dp_reduce_scatter(
    local_hidden_states: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
) -> None:
    dp_reduce_scatter_tensor(local_hidden_states, hidden_states)


def _dp_scatter_step(
    local_hidden_states: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
) -> None:
    dp_scatter(local_hidden_states, hidden_states, forward_batch)


def moe_cp_take_back(hidden_states: torch.Tensor, rows: List[int]) -> torch.Tensor:
    moe_cp_rank = get_moe_cp_rank()
    # The allgather was padded to max_tokens_per_rank (equal chunks).
    # Extract this rank's actual (non-padded) tokens from its chunk.
    max_tokens_per_rank = max(rows)
    actual_local_tokens = rows[moe_cp_rank]
    return hidden_states.narrow(
        0, moe_cp_rank * max_tokens_per_rank, actual_local_tokens
    ).contiguous()


def to_dp_local(
    step: Callable[[torch.Tensor, torch.Tensor, ForwardBatch], None],
    forward_batch: ForwardBatch,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    local_hidden_states = get_local_dp_buffer(_dp_scatter_group())
    step(local_hidden_states, hidden_states, forward_batch)
    return local_hidden_states


def all_reduce_to_dp_local(
    group: GroupCoordinator, forward_batch: ForwardBatch, hidden_states: torch.Tensor
) -> torch.Tensor:
    return to_dp_local(_dp_scatter_step, forward_batch, group.all_reduce(hidden_states))


def keep_output(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    forward_batch: ForwardBatch,
):
    return hidden_states, residual


def update_attn_tp_gather_output(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    forward_batch: ForwardBatch,
    update: ResidualUpdate = PLAIN_ADD,
    gather: Optional[Callable] = None,
):
    """Write the output into the residual on this rank's slice, then gather it
    over attention TP (see attn_tp_gather_with)."""
    hidden_states = update.update(hidden_states, residual)
    return attn_tp_gather_with(hidden_states, gather), None


def attn_tp_gather_with(
    hidden_states: torch.Tensor, gather: Optional[Callable]
) -> torch.Tensor:
    """Gather this rank's attention-TP slice of the rows into all of them: in
    the stage's own ``gather`` when it takes the batch, else the boundary's."""
    gathered = gather(hidden_states) if gather is not None else None
    return attn_tp_gather(hidden_states) if gathered is None else gathered


def residual_slice_output(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    sums: bool,
    gathers_back: bool,
    update: ResidualUpdate,
):
    """Bring the FFN output onto the slice of the rows the residual is on:
    a reduce-scatter that also completes its sum when ``sums``, else this
    rank's slice of the complete output. With ``gathers_back`` it is
    written into the residual there and the full rows are gathered back."""
    parallel = get_parallel()
    if sums:
        hidden_states, _ = tp_reduce_scatter(hidden_states, None)
    else:
        hidden_states = hidden_states.tensor_split(parallel.tp_size)[parallel.tp_rank]
    if not gathers_back:
        return hidden_states, residual
    local_states = update.update(hidden_states, residual)
    hidden_states = local_states.new_empty(
        local_states.shape[0] * parallel.tp_size, *local_states.shape[1:]
    )
    parallel.tp_group.all_gather_into_tensor(hidden_states, local_states)
    return hidden_states, None


def attn_tp_slice_output(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    forward_batch: ForwardBatch,
):
    assert residual is None, "not yet handled residual!=None"
    return attn_tp_slice(hidden_states), None


def attn_cp_take_back_output(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    forward_batch: ForwardBatch,
):
    """DSA and MLA CP: this rank's shard of a complete output gathered in
    equal shards over the attention-CP group."""
    parallel = get_parallel()
    shard = hidden_states.tensor_split(parallel.attn_cp_size)[parallel.attn_cp_rank]
    return shard, residual


def attn_cp_reduce_scatter_output(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    forward_batch: ForwardBatch,
):
    """DSA and MLA CP: sum the FFN output over the attention-CP group and
    keep this rank's shard."""
    return attn_cp_interleave_reduce_scatter(hidden_states), residual


def dp_cp_take_back_output(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    forward_batch: ForwardBatch,
):
    """This rank's CP shard of the rows the DP gather put in its DP group's
    slot, at the shard's padded length with the padding zeroed."""
    held = forward_batch.attn_cp_metadata.per_rank_actual_token
    local_hidden_states = get_local_dp_buffer(_dp_scatter_group())[
        : held[get_parallel().attn_cp_rank]
    ]
    dp_scatter(
        local_hidden_states,
        hidden_states,
        forward_batch,
        _cp_shard_token_rows(forward_batch),
    )
    return local_hidden_states, residual


def moe_cp_take_back_output(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    forward_batch: ForwardBatch,
):
    """Return a MoE output computed on the MoE-CP-gathered rows to this rank's attention rows.

    Once the exit has completed the MoE output's sum, all ranks in the moe_cp
    group hold the full MoE result for all cp_per_moe token chunks. We simply
    slice out this rank's CP-local portion.

    If DP>1, further scatter back to the local DP slice.
    """
    # Only scatter back during prefill; decode was never allgathered so no-op.
    # CP extend has non-zero tokens per rank, and decode skips this path.
    rows = moe_cp_gathered_rows(forward_batch)
    if rows is not None:
        hidden_states = moe_cp_take_back(hidden_states, rows)

    if get_parallel().attn_dp_size > 1:
        hidden_states = to_dp_local(_dp_scatter_step, forward_batch, hidden_states)

    return hidden_states, residual


# ============================================================================
# The layer-boundary all-gather's fp8 wire — the default path of the context-parallel
# serving form.
#
# Shape: with input-scattered off, every boundary gathers whole rows of the bf16 residual
# stream (hidden 4096 = 8 KiB/token), and 134 MB RS/AG costs ~2.9 ms == ~40 GB/s on this
# machine's PCIe ring no matter what the NCCL knobs say. So the bytes are the only movable
# quantity. The gather concatenates along **tokens** and the quantisation groups along
# **hidden** in 128s: orthogonal, so quant(shard) -> AG is byte-for-byte the same as
# AG -> quant(full). The consumers (q_a_proj, kv_a_proj_with_mqa, the MoE expert GEMMs) are
# block-fp8 with that same 128-wide grouping, so this puts their activation quant on the wire
# instead of doing it twice. Cost per token: 4096 B + 128 B (32 fp32 scales) = 51.5% of bf16.
#
# Two gathers (payload, scales) and one fused dequant into the caller's bf16 output. The
# fused pass is the whole difference between +3.5% and +9% end to end: the naive three-pass
# version (repeat_interleave the scale, cast, multiply) cost 848 us per 16K row block
# (196 + 222 + 429), this one costs 111 us.
#
# Env, read fresh on every qualifying call (so a wrong value can be half-on across ranks —
# which is why scripts/start_glm53flash.sh asserts the container env):
#   METAINFER_GLM_FLASH_CP_FP8_ALL_GATHER_MODE           = off | all   (recipe default: all)
#   METAINFER_GLM_FLASH_CP_FP8_ALL_GATHER_MIN_ROWS  = local-row floor, default 256; below it the second gather
#                                and the kernel launch cost more than the bytes saved, so
#                                small decode batches stay on the bf16 path.
# ============================================================================
CP_AG_FP8_HIDDEN = 4096  # residual-stream width this hook is written for (GLM-5.3-Flash)
CP_AG_FP8_GROUP = 128  # quantisation group along hidden, matching the block-fp8 GEMMs
CP_AG_FP8_TAG = "CP-AG-fp8"


def _install_cp_ag_fp8():
    import os

    mode = os.environ.get("METAINFER_GLM_FLASH_CP_FP8_ALL_GATHER_MODE", "off").strip().lower()
    if mode in ("", "off", "0"):
        return
    min_rows = int(os.environ.get("METAINFER_GLM_FLASH_CP_FP8_ALL_GATHER_MIN_ROWS", "256"))
    fp4 = os.environ.get("METAINFER_GLM_FLASH_ENABLE_CP_FP4_ALL_GATHER", "off").strip().lower() in (
        "1",
        "on",
        "all",
    )
    CP_AG_FP4_TAG = "CP-AG-fp4"
    hidden = CP_AG_FP8_HIDDEN
    gs = CP_AG_FP8_GROUP
    stats = {"q": 0, "skip": 0}

    import triton
    import triton.language as tl

    @triton.jit
    def _cp_ag_dequant_kernel(
        X, S, Y, M, K: tl.constexpr, G: tl.constexpr, SS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < M * K
        rows = offs // K
        cols = offs % K
        v = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(S + rows * SS + cols // G, mask=mask, other=0.0)
        tl.store(Y + offs, (v * s).to(tl.bfloat16), mask=mask)

    # ---- fp4 (e2m1, mxfp4-style) wire ----------------
    # The AG is 131 ms of the 757 ms 16K prefill pass (17%) and sits on the byte
    # floor, so the only movable quantity is the width of a row. e2m1 packs two
    # values per byte with a per-32 scale: 2048 B payload + 128 B scales per row
    # = 2176 B against fp8's 4224 B (1.94x fewer bytes). Precision is the price
    # and the quality gate is the judge -- METAINFER_GLM_FLASH_ENABLE_CP_FP4_ALL_GATHER=1 selects it, default
    # off stays byte-for-byte the adopted fp8 wire.
    @triton.jit
    def _e2m1_idx(t):
        return tl.where(
            t < 0.25, 0,
            tl.where(t < 0.75, 1,
                     tl.where(t < 1.25, 2,
                              tl.where(t < 1.75, 3,
                                       tl.where(t < 2.5, 4,
                                                tl.where(t < 3.5, 5,
                                                         tl.where(t < 5.0, 6, 7)))))))

    @triton.jit
    def _cp_ag_quant_fp4_kernel(X, Y, S, NG, K: tl.constexpr, G: tl.constexpr,
                                SS: tl.constexpr, NR: tl.constexpr):
        pid = tl.program_id(0)
        gid = pid * NR + tl.arange(0, NR)
        m = gid < NG
        row = gid // SS
        g = gid % SS
        e = tl.arange(0, G // 2)
        base = row[:, None] * K + g[:, None] * G + 2 * e[None, :]
        x0 = tl.load(X + base, mask=m[:, None], other=0.0).to(tl.float32)
        x1 = tl.load(X + base + 1, mask=m[:, None], other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x0), axis=1), tl.max(tl.abs(x1), axis=1))
        s = tl.maximum(amax, 1e-12) / 6.0
        c0 = _e2m1_idx(tl.abs(x0) / s[:, None]) + tl.where(x0 < 0, 8, 0)
        c1 = _e2m1_idx(tl.abs(x1) / s[:, None]) + tl.where(x1 < 0, 8, 0)
        oy = row[:, None] * (K // 2) + g[:, None] * (G // 2) + e[None, :]
        tl.store(Y + oy, (c0 + c1 * 16).to(tl.uint8), mask=m[:, None])
        tl.store(S + row * SS + g, s.to(tl.float16), mask=m)

    @triton.jit
    def _cp_ag_dequant_fp4_kernel(X, S, Y, N, K: tl.constexpr, G: tl.constexpr,
                                  SS: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        row = offs // K
        col = offs % K
        packed = tl.load(
            X + row * (K // 2) + col // 2, mask=mask, other=0
        ).to(tl.int32)
        code = tl.where(col % 2 == 0, packed & 15, (packed >> 4) & 15)
        idx = code & 7
        lev = tl.where(
            idx == 0, 0.0,
            tl.where(idx == 1, 0.5,
                     tl.where(idx == 2, 1.0,
                              tl.where(idx == 3, 1.5,
                                       tl.where(idx == 4, 2.0,
                                                tl.where(idx == 5, 3.0,
                                                         tl.where(idx == 6, 4.0, 6.0)))))))
        val = tl.where(code > 7, -lev, lev)
        s = tl.load(S + row * SS + col // G, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + offs, (val * s).to(tl.bfloat16), mask=mask)

    from sglang.srt.distributed.parallel_state import GroupCoordinator

    orig = GroupCoordinator.all_gather_into_tensor

    def patched(self, output, input_):
        try:
            engage = (
                input_.dim() == 2
                and input_.shape[-1] == hidden
                and input_.dtype == torch.bfloat16
                and self.world_size > 1
                and input_.shape[0] >= min_rows
                and output.shape[0] == input_.shape[0] * self.world_size
                and output.shape[1] == hidden
            )
        except Exception:
            engage = False
        if not engage:
            stats["skip"] += 1
            return orig(self, output, input_)

        from sglang.kernels.ops.quantization.fp8_kernel import (
            per_token_group_quant_fp8,
        )

        rows, cols = input_.shape
        out_rows = rows * self.world_size
        local = input_ if input_.is_contiguous() else input_.contiguous()

        if fp4:
            g4 = 32
            ss4 = cols // g4
            nr = 32
            q4 = torch.empty((rows, cols // 2), dtype=torch.uint8, device=local.device)
            sc4 = torch.empty((rows, ss4), dtype=torch.float16, device=local.device)
            _cp_ag_quant_fp4_kernel[(triton.cdiv(rows * ss4, nr),)](
                local, q4, sc4, rows * ss4, cols, g4, ss4, nr,
            )
            out_q4 = torch.empty(
                (out_rows, cols // 2), dtype=torch.uint8, device=local.device
            )
            out_s4 = torch.empty(
                (out_rows, ss4), dtype=torch.float16, device=local.device
            )
            orig(self, out_q4, q4)
            orig(self, out_s4, sc4)
            out_flat = output if output.is_contiguous() else output.contiguous()
            _cp_ag_dequant_fp4_kernel[(triton.cdiv(out_rows * cols, 1024),)](
                out_q4, out_s4, out_flat, out_rows * cols, cols, g4, ss4, 1024,
            )
            stats["q"] += 1
            if stats["q"] % 256 == 1:
                print(
                    f"[{CP_AG_FP4_TAG}] engaged#{stats['q']} rows={rows} "
                    f"out={tuple(output.shape)} per_row={cols // 2 + ss4 * 2}B "
                    f"skip={stats['skip']}",
                    flush=True,
                )
            return output

        q, scale = per_token_group_quant_fp8(local, gs)
        out_q = torch.empty(
            (out_rows, cols), dtype=torch.uint8, device=q.device
        )
        out_s = torch.empty(
            (out_rows, scale.shape[1]), dtype=scale.dtype, device=scale.device
        )
        orig(self, out_q, q.view(torch.uint8))
        orig(self, out_s, scale)
        out_flat = output if output.is_contiguous() else output.contiguous()
        _cp_ag_dequant_kernel[(triton.cdiv(out_rows * cols, 1024),)](
            out_q.view(q.dtype), out_s, out_flat, out_rows, cols, gs,
            out_s.stride(0), 1024,
        )
        stats["q"] += 1
        if stats["q"] % 256 == 1:
            print(
                f"[{CP_AG_FP8_TAG}] engaged#{stats['q']} rows={rows} out={tuple(output.shape)} "
                f"skip={stats['skip']}",
                flush=True,
            )
        return output

    GroupCoordinator.all_gather_into_tensor = patched
    print(
        f"[{CP_AG_FP8_TAG}] hook installed (mode={mode}, min_rows={min_rows})",
        flush=True,
    )


_install_cp_ag_fp8()


# ============================================================================
# The layer-boundary reduce-scatter's fp8 wire — the other half of the same change.
#
# Why this half could not be done the same way as the gather above: a reduce-scatter is an
# **accumulation**. Each rank puts 7/8 of its partial-sum block on the ring, so the wire carries
# 2*(N-1)/N*S per rank (117.4 MB sent + 117.4 MB received at 134.2 MB in). Quantising it in place does
# not work — quant(p1)+...+quant(p8) is not quant(p1+...+p8), and NCCL has no fp8 reduction. So the
# sum moves **off** the wire instead: every rank quantises its own partial sum, one equal-split
# all-to-all delivers each rank's fp8 shard to the rank that owns those rows (pure movement — NCCL
# only has to move bytes, not understand fp8), and one fused Triton kernel accumulates the 8 fp8
# partials in fp32 in rank order, writing straight into the caller's bf16 output. Wire drops to
# (N-1)/N*S: **234.8 -> 117.4 MB per rank (-50%)**.
#
# Measured on 60.7 at rows=16384 (8 ranks, production NCCL env): native bf16 reduce-scatter 2.932 ms,
# this path 1.701 ms — **1.72x**, both including the local quantise and sum. Numerics on random bf16:
# mean abs error 0.0288 against a reference absmean of 1.128 (2.55% relative), cosine 0.99966 — the
# same order as the AG half above, except there the residual stream is rounded once and here each of
# the 8 partials is rounded once before summing.
#
# Alias safety: the CP boundary hands `output` a dim-0 slice of `input.tensor_split()`, i.e. `output`
# is a **view of the input**. The quantise therefore has to finish reading `input` before anything
# writes `output`; the sequence below keeps that order on the caller's stream (no extra sync, no copy).
#
# Env, same fresh-read-every-call contract as the AG half:
#   METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_MODE           = off | all   (recipe default: all)
#   METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_MIN_ROWS  = global-row floor, default 256; below it the quantise plus the sum
#                                kernel cost more than the bytes they save, so small decode batches
#                                stay on the native path — bitwise unchanged, which is why decode is
#                                reported as "unaffected" rather than "slightly better".
#   METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_BLOCK_COLS     = columns per program in the sum kernel, default 1024; must be a power
#                                of two that divides 4096 (validated at install, see below — the
#                                silent-failure modes are precisely the out-of-range ones).
# ⚠️ SGLANG_ENABLE_DETERMINISTIC_INFERENCE disables this hook: the local sum is fp32 in a fixed rank
#    order, so it is reproducible run to run, but its summation order differs from NCCL's ring — a run
#    that must match a bf16-wire reference bit for bit keeps the native path.
# ============================================================================
CP_RS_FP8_HIDDEN = 4096  # residual-stream width this hook is written for (GLM-5.3-Flash)
CP_RS_FP8_GROUP = 128  # quantisation group along hidden, matching the block-fp8 GEMMs
CP_RS_FP8_TAG = "CP-RS-fp8"


def _install_cp_rs_fp8():
    import os

    mode = os.environ.get("METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_MODE", "off").strip().lower()
    if mode in ("", "off", "0"):
        return
    min_rows = int(os.environ.get("METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_MIN_ROWS", "256"))
    block = int(os.environ.get("METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_BLOCK_COLS", "1024"))
    hidden = CP_RS_FP8_HIDDEN
    gs = CP_RS_FP8_GROUP
    # The sum kernel's grid is (hidden_rows, hidden // block), i.e. one program per (output row,
    # column block). Two of the three ways to get `block` wrong are **silent**, so refuse to install
    # rather than let them reach a boundary:
    #   * block > hidden      -> the second grid dimension is 0, and Triton's launcher skips a launch
    #                            whose grid is empty: the caller's output keeps whatever it held and
    #                            the residual stream is corrupted with no error anywhere;
    #   * block not dividing  -> the tail columns of every row are never written (same silent shape);
    #   * block not a power of two -> `tl.arange(0, BLOCK)` fails loudly at compile time.
    # Every power of two up to `hidden` divides it, so the only silent values are > hidden (8192, ...).
    # `scripts/start_glm53flash.sh` asserts that the value reaches every rank; it cannot know the
    # shape, which is why the range check has to live here.
    if block < 1 or block & (block - 1) or hidden % block:
        raise ValueError(
            f"[{CP_RS_FP8_TAG}] METAINFER_GLM_FLASH_CP_FP8_REDUCE_SCATTER_BLOCK_COLS={block} is unusable: it must be a power of two "
            f"that divides {hidden} (so 1..{hidden}). The sum kernel covers the row in "
            f"{hidden} // block column blocks; a block that does not divide {hidden} leaves the row "
            f"tail unwritten, and a block larger than {hidden} yields an empty grid that Triton skips "
            f"without an error — both corrupt the residual stream silently."
        )
    stats = {"q": 0, "skip": 0}

    import triton
    import triton.language as tl
    import torch.distributed as _pdist

    @triton.jit
    def _cp_rs_sum_kernel(
        Q, S, Y, R, H: tl.constexpr, G: tl.constexpr, WS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # One program per (output row, column block). The 8 partials of a row are stacked with a
        # row stride of R (the shard height), in rank order — a fixed order, so the result does not
        # depend on how the CTAs happen to be scheduled.
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK + tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        ss = H // G
        for s in tl.static_range(WS):
            r = s * R + row
            q = tl.load(Q + r * H + cols).to(tl.float32)
            sc = tl.load(S + r * ss + (cols // G))
            acc += q * sc
        tl.store(Y + row * H + cols, acc.to(tl.bfloat16))

    from sglang.srt.distributed.parallel_state import GroupCoordinator

    orig = GroupCoordinator.reduce_scatter_tensor

    def _deterministic_on():
        try:
            from sglang.srt.environ import envs

            return bool(envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get())
        except Exception:
            return False

    def patched(self, output, input_):
        engage = False
        if not _deterministic_on():
            try:
                engage = (
                    input_.dim() == 2
                    and input_.shape[-1] == hidden
                    and input_.dtype == torch.bfloat16
                    and input_.is_contiguous()
                    and output.dim() == 2
                    and output.is_contiguous()
                    and self.world_size > 1
                    and input_.shape[0] >= min_rows
                    and input_.shape[0] % self.world_size == 0
                    and output.shape[0] == input_.shape[0] // self.world_size
                    and output.shape[1] == hidden
                )
            except Exception:
                engage = False
        if not engage:
            stats["skip"] += 1
            return orig(self, output, input_)

        from sglang.kernels.ops.quantization.fp8_kernel import (
            per_token_group_quant_fp8,
        )

        ws = self.world_size
        rows, cols = input_.shape
        r = rows // ws
        # Read before write: `output` may alias `input` (the CP boundary passes a dim-0 slice of it),
        # so the quantise has to be complete before the kernel stores into `output`.
        q, scale = per_token_group_quant_fp8(input_, gs)
        q_recv = torch.empty((rows, cols), dtype=torch.uint8, device=q.device)
        s_recv = torch.empty(
            (rows, cols // gs), dtype=scale.dtype, device=scale.device
        )
        # Equal split **in rows**, not in flat elements: each rank keeps one shard and receives one
        # from every other rank. Getting this wrong is an immediate "Split sizes doesn't match total
        # dim 0 size" from the first forward.
        splits = [r] * ws
        _pdist.all_to_all_single(
            q_recv,
            q.view(torch.uint8),
            output_split_sizes=splits,
            input_split_sizes=splits,
            group=self.device_group,
        )
        _pdist.all_to_all_single(
            s_recv,
            scale,
            output_split_sizes=splits,
            input_split_sizes=splits,
            group=self.device_group,
        )
        _cp_rs_sum_kernel[(r, cols // block)](
            q_recv.view(q.dtype), s_recv, output, r, cols, gs, ws, block
        )
        stats["q"] += 1
        if stats["q"] % 256 == 1:
            print(
                f"[{CP_RS_FP8_TAG}] engaged#{stats['q']} rows={rows} "
                f"out={tuple(output.shape)} skip={stats['skip']}",
                flush=True,
            )
        return output

    # Class-level replacement: the gate is the **shape**, not the call site, so any other caller that
    # passes the same tile shape is taken over as well (communicator.py does its own TP-group RS).
    # Under this serving form the attn-CP group and the TP group are both 8 ranks on the same
    # devices, so a taken-over call is the same sum with a different summation order; see
    # overlays/cp/README.md ("the gate is shape-level, not call-site-level").
    GroupCoordinator.reduce_scatter_tensor = patched
    print(
        f"[{CP_RS_FP8_TAG}] hook installed (mode={mode}, min_rows={min_rows}, "
        f"block={block})",
        flush=True,
    )


_install_cp_rs_fp8()


# ============================================================================
# KDA (linear attention) q/k/v/o projections on an fp8
# wire for PREFILL only.
#
# Why: in the 16K prefill pass (757 ms steady) the two bf16 GEMMs of each of the
# 34 KDA layers cost ~100 ms (13%) and run at the measured bf16 peak (133-138
# TFLOPS). The same shapes in blockwise fp8 (e4m3, 128x128) are 1.77-1.98x
# faster at M=16384 (measured on this box) -- but 4x SLOWER at M<=512, so the
# decode path must stay bf16. Hence a token-count switch, not a global swap.
#
# Weights are quantized on the fly, once per layer per prefill pass, into a
# per-role scratch slot (cleared when the layer index wraps) so the change
# costs no steady GPU memory and leaves the KV pool untouched.
#
# METAINFER_GLM_FLASH_KDA_FP8_MODE = off | all | qkv | o        (default off == production)
# METAINFER_GLM_FLASH_KDA_FP8_MIN_TOKENS                   (default 2048)
# ============================================================================
# ============================================================================
# CP order-permutation folding.
#
# Why: with `--attn-cp-size 8 --enable-prefill-cp --cp-strategy interleave`, the
# KDA (linear-attention) block runs on the *full* sequence on every rank (its
# heads are TP-sharded, and the causal conv/scan needs every position), while
# the layer boundary's collective hands rows back in **rank-major** order.
# `Glm5NextLinearAttention.forward` therefore converts twice per layer via
# `cp_interleave_to_sequence_order` / `cp_sequence_to_interleave_order`:
# a [8,2048,4096] transpose-copy, a 16384x4096 copy and a 16384x4096 zero-fill,
# ~0.68 ms x 34 layers per 16K pass (measured 4.2% of the pass, all of it at
# DRAM peak -- these copies cannot be made faster, only removed).
#
# Both conversions are pure **row permutations**, and the tensors on either side
# are consumed by the blockwise fp8 quant that already runs for the KDA
# projections. So the permutation rides along inside that quant for free: the
# quant kernel reads source row idx[j] and writes output row j. Measured here at
# [16384, 4096]: library quant 157 us, index_select 212 us, transpose-copy
# 232 us, **permuted quant 160 us**.
#
# Directions:
#   qkv projection input : rank-major -> sequence order   (idx = seq)
#   o_proj input         : sequence order -> rank-major   (idx = inverse)
#     (`o_proj` is row-linear with no bias, so permuting its *input* rows
#      permutes its output rows -- exactly what the reverse conversion produced.)
#
# Guards so a mismatch can only ever fall back to the upstream path:
#   * only for `is_interleave_extend` batches (prefill CP),
#   * only at hidden width 4096 and rows >= METAINFER_GLM_FLASH_KDA_FP8_MIN_TOKENS (the same
#     gate the fp8 projection uses; the 1K families stay bf16 and keep the
#     upstream conversions),
#   * only when `total_seq_lens == gathered rows` (no CP padding); the padded
#     case keeps the upstream path, which zero-fills the tail after the GEMM,
#   * the reverse conversion is skipped only when the o_proj quant actually
#     applied the inverse permutation (tracked per layer).
#
# METAINFER_GLM_FLASH_CP_PERMUTATION_MODE = off | all                   (default off == production)
# ============================================================================
_CP_PERM = {"quant": None, "min_tok": 1 << 30, "qkv_on": False, "o_on": False}
_CP_PERM_WIDTH = 4096


def _install_kda_fp8():
    import os
    import re

    mode = os.environ.get("METAINFER_GLM_FLASH_KDA_FP8_MODE", "off").strip().lower()
    if mode in ("", "off", "0"):
        return
    min_tok = int(os.environ.get("METAINFER_GLM_FLASH_KDA_FP8_MIN_TOKENS", "2048"))
    do_qkv = mode in ("all", "qkv")
    do_o = mode in ("all", "o")

    import torch
    from sglang.srt.layers.linear import (
        RowParallelLinear,
        MergedColumnParallelRepeatedLinear,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        cutlass_w8a8_block_fp8_linear_with_fallback as _fp8_linear,
    )

    BLK = 128
    STATE = {"pass": 0, "last": -1, "cache": {}}
    STATS = {"qkv": 0, "o": 0, "skip": 0}

    def _layer_idx(prefix):
        m = re.search(r"layers\.(\d+)\.", prefix or "")
        return int(m.group(1)) if m else -1

    def _bump(idx):
        # Layers run in ascending order inside one forward; wrapping means a new
        # pass, so the per-layer fp8 copies are stale and get dropped.
        if idx <= STATE["last"]:
            STATE["pass"] += 1
            STATE["cache"].clear()
        STATE["last"] = idx

    def _quant_block(w):
        """(N,K) bf16 -> (N,K) e4m3 with per 128x128 block scales (N//128,K//128)."""
        n, k = w.shape
        nn, nk = n // BLK, k // BLK
        bv = w.view(nn, BLK, nk, BLK).permute(0, 2, 1, 3).reshape(nn, nk, BLK * BLK)
        amax = bv.abs().amax(dim=2).clamp_min(1e-12).to(torch.float32)
        s = amax / 448.0
        q = (bv.to(torch.float32) / s.unsqueeze(2)).to(torch.float8_e4m3fn)
        q = q.view(nn, nk, BLK, BLK).permute(0, 2, 1, 3).reshape(n, k).contiguous()
        return q, s

    def _cached(role, idx, w, pad_to=None):
        _bump(idx)
        key = (role, idx)
        hit = STATE["cache"].get(key)
        if hit is not None:
            return hit
        if pad_to is not None and pad_to != w.shape[0]:
            pad = torch.zeros(
                (pad_to - w.shape[0], w.shape[1]), dtype=w.dtype, device=w.device
            )
            w = torch.cat((w.detach(), pad), dim=0)
        else:
            w = w.detach()
        q, s = _quant_block(w)
        STATE["cache"][key] = (q, s)
        return q, s

    def _usable(x):
        return (
            x is not None
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and x.shape[0] >= min_tok
            and x.shape[-1] % BLK == 0
        )

    orig_row_init = RowParallelLinear.__init__
    orig_rep_init = MergedColumnParallelRepeatedLinear.__init__

    def row_init(self, input_size, output_size, *a, **kw):
        orig_row_init(self, input_size, output_size, *a, **kw)
        prefix = kw.get("prefix") or ""
        if not (do_o and prefix.endswith(".o_proj")):
            return
        if not (input_size == 8192 and output_size == 4096):
            return
        # Only where the linear must NOT reduce: the KDA layer is built with
        # reduce_results=False and the layer boundary completes the sum.
        if getattr(self, "reduce_results", True) or self.bias is not None:
            return
        if not self.weight.is_contiguous():
            return
        idx = _layer_idx(prefix)
        orig = self.forward

        def forward(input_):
            if _usable(input_):
                w = self.weight
                q, s = _cached("o", idx, w)
                # Row permutation folded into the quant: the CP order conversion
                # that used to run before this GEMM is skipped, so the quant reads
                # rows in rank-major order and the GEMM writes them that way.
                perm = _CP_PERM["quant"]
                got = perm(input_, "o") if perm is not None else None
                if got is not None:
                    y = _fp8_linear(got[0], q, [BLK, BLK], s, input_scale=got[1])
                else:
                    y = _fp8_linear(input_.contiguous(), q, [BLK, BLK], s)
                STATS["o"] += 1
                if STATS["o"] % 256 == 1:
                    print(
                        f"[KDA-fp8] engaged o rows={tuple(input_.shape)[0]} "
                        f"pass={STATE['pass']}",
                        flush=True,
                    )
                return (y, None)
            STATS["skip"] += 1
            return orig(input_)

        self.forward = forward

    def rep_init(self, input_size, output_sizes, *a, **kw):
        orig_rep_init(self, input_size, output_sizes, *a, **kw)
        prefix = kw.get("prefix") or ""
        if not (do_qkv and prefix.endswith(".fused_qkvbfg_a_proj")):
            return
        w = self.weight
        n_total = w.shape[0]
        # q|k|v rows are head-sharded and 128-divisible; the tail (b, f_a, g_a)
        # is 264 rows here, so pad the whole thing up to a 128 multiple and slice
        # the GEMM output back: padding rows are zeros and contribute nothing.
        pad_to = ((n_total + BLK - 1) // BLK) * BLK
        idx = _layer_idx(prefix)
        orig = self.forward

        def forward(input_):
            if _usable(input_):
                q, s = _cached("qkv", idx, w, pad_to=pad_to)
                perm = _CP_PERM["quant"]
                got = perm(input_, "qkv") if perm is not None else None
                if got is not None:
                    y = _fp8_linear(got[0], q, [BLK, BLK], s, input_scale=got[1])
                else:
                    y = _fp8_linear(input_.contiguous(), q, [BLK, BLK], s)
                STATS["qkv"] += 1
                if STATS["qkv"] % 256 == 1:
                    print(
                        f"[KDA-fp8] engaged qkv rows={tuple(input_.shape)[0]} "
                        f"n={n_total} pad={pad_to} pass={STATE['pass']}",
                        flush=True,
                    )
                return y[:, :n_total]
            STATS["skip"] += 1
            return orig(input_)

        self.forward = forward

    # Isolated owner port preserves the same per-pass QKV scratch lifecycle.
    globals()["_METAINFER_KDA_FP8_BUMP"] = _bump
    RowParallelLinear.__init__ = row_init
    MergedColumnParallelRepeatedLinear.__init__ = rep_init
    # Publish the gates the CP-permutation fold has to match exactly, so that the
    # upstream order conversions are only skipped where this fp8 path engages.
    _CP_PERM["min_tok"] = min_tok
    _CP_PERM["qkv_on"] = do_qkv
    _CP_PERM["o_on"] = do_o
    print(
        f"[KDA-fp8] hook installed (mode={mode}, min_tokens={min_tok})",
        flush=True,
    )


_install_kda_fp8()


# ---------------------------------------------------------------------------
# CP layout handling uses four independent installers:
#
#   _install_cp_layout()    patches the two order-conversion entry points **once**
#                           and dispatches at call time
#   _install_cp_fold()      the two conversions folded into the fp8 quantisation
#                           (`METAINFER_GLM_FLASH_CP_PERMUTATION_MODE=all` AND `METAINFER_GLM_FLASH_KDA_FP8_MODE=all`)
#   _install_cp_move()      one-pass reorder for the batches the fold declines
#                           (`METAINFER_GLM_FLASH_ENABLE_CP_MOVE`, default on — **lossless**)
#   _install_cp_noop_cat()  the zero-width `cat` removals
#                           (`METAINFER_GLM_FLASH_ENABLE_CP_CONCAT_ELISION`, default on — **lossless**)
#
# They are separate entry points on purpose. The first version kept all of this
# inside one `_install_cp_perm()`, whose early return (PERM off, or the KDA fp8
# path not active) silently took the two lossless halves with it — so
# `METAINFER_GLM_FLASH_ENABLE_CP_MOVE=on` did nothing unless the fold was also on, and no
# configuration enabled only the reorder.
# ---------------------------------------------------------------------------
_CP_LAYOUT = {
    "wrapped": False,
    "fold": False,
    "move": False,
    "cat": False,
    "seq_fold": None,
    "inter_fold": None,
    "seq_move": None,
    "inter_move": None,
    "orig_to_seq": None,
    "orig_to_inter": None,
    "try_cat_db": None,
}
_CP_IDX_CACHE = {}


def _cp_regular_maps(n_rows, meta):
    """Sequence <-> rank-major maps for a *regular* batch, else None.

    "Regular" means the CP permutation describes the batch exactly: divisible by
    CP, not row-padded (`total_seq_lens == n_rows`), and no `gather_index`
    (which makes the tail rows an arbitrary gather rather than the regular
    permutation). The fold and the one-pass move need exactly this map.
    """
    import torch

    try:
        from sglang.srt.runtime_context import get_parallel

        cp = int(get_parallel().attn_cp_size)
    except Exception:
        return None
    if cp <= 1 or n_rows % cp:
        return None
    # Adaptivity guard taken from the KDA to CP transfer measurements: when the
    # batch is ragged, the tail rows are gathered through `gather_index`
    # (an arbitrary gather, not the regular CP permutation), so a folded index
    # map would be wrong. Upstream's `total_seq_lens == n_rows` check usually
    # catches this, but not always -- be explicit.
    if getattr(meta, "gather_index", None) is not None:
        return None
    total = getattr(meta, "total_seq_lens", None)
    if total is None or int(total) != n_rows:
        return None  # CP padding: keep the upstream zero-fill path
    key = (n_rows, cp)
    got = _CP_IDX_CACHE.get(key)
    if got is not None:
        return got
    rows = n_rows // cp
    ar = torch.arange(n_rows, device="cuda")
    src = (ar % cp) * rows + (ar // cp)  # out row j (sequence order) <- src row
    seq = src.to(torch.int32)
    inv = torch.argsort(src).to(torch.int32)  # out row t (rank-major) <- src row
    _CP_IDX_CACHE[key] = (seq, inv)
    return seq, inv


def _install_cp_layout():
    """Patch `cp_interleave_to_sequence_order` / `..._interleave_order` once."""
    if _CP_LAYOUT["wrapped"]:
        return True
    try:
        from sglang.srt.layers.cp import interleave as _il
        from sglang.srt.layers.cp.interleave import is_interleave_extend
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[CP-layout] not installed (import failed: {exc})", flush=True)
        return False

    _CP_LAYOUT["il"] = _il
    _CP_LAYOUT["is_interleave_extend"] = is_interleave_extend
    orig_to_seq = _il.cp_interleave_to_sequence_order
    orig_to_inter = _il.cp_sequence_to_interleave_order
    # Kept for the byte-check reference: the module attributes below are replaced,
    # so calling the module again from inside a wrapper would recurse.
    _CP_LAYOUT["orig_to_seq"] = orig_to_seq
    _CP_LAYOUT["orig_to_inter"] = orig_to_inter

    def _to_seq(hidden_states, forward_batch):
        try_db = _CP_LAYOUT["try_cat_db"]
        if try_db is not None:
            try_db()  # no-op once the dsa module has been patched
        # Order matters: the fold removes the pass entirely, the move replaces
        # three passes with one, upstream is the reference implementation.
        for slot in ("seq_fold", "seq_move"):
            fn = _CP_LAYOUT[slot]
            if fn is not None:
                out = fn(hidden_states, forward_batch)
                if out is not None:
                    return out
        return orig_to_seq(hidden_states, forward_batch)

    def _to_inter(hidden_states, forward_batch, gathered_rows):
        for slot in ("inter_fold", "inter_move"):
            fn = _CP_LAYOUT[slot]
            if fn is not None:
                out = fn(hidden_states, forward_batch, gathered_rows)
                if out is not None:
                    return out
        return orig_to_inter(hidden_states, forward_batch, gathered_rows)

    _il.cp_interleave_to_sequence_order = _to_seq
    _il.cp_sequence_to_interleave_order = _to_inter
    _CP_LAYOUT["wrapped"] = True
    return True


def _install_cp_move():
    """One-pass CP reorder for the batches the fold declines (lossless).

    Independent of `METAINFER_GLM_FLASH_CP_PERMUTATION_MODE` and of `METAINFER_GLM_FLASH_KDA_FP8_MODE`: it covers exactly the
    batches the fold cannot describe (fold off, prefills below the KDA row gate,
    padded/ragged batches) and turns upstream's `new_zeros + copy +
    transpose-contiguous` into one pass.
    """
    import os

    import torch
    import triton
    import triton.language as tl

    if os.environ.get("METAINFER_GLM_FLASH_ENABLE_CP_MOVE", "1").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return
    if not _install_cp_layout():
        return

    is_interleave_extend = _CP_LAYOUT["is_interleave_extend"]
    move = {
        "check": os.environ.get("METAINFER_GLM_FLASH_ENABLE_CP_MOVE_CHECK", "0").strip().lower()
        in ("1", "all", "on", "true"),
        "n": 0,
        "bad": 0,
        "ok": 0,
    }

    @triton.jit
    def _cp_row_move_kernel(X, Y, IDX, D: tl.constexpr, BD: tl.constexpr):
        row = tl.program_id(0)
        src = tl.load(IDX + row).to(tl.int64)
        cols = tl.arange(0, BD)
        mask = cols < D
        keep = src >= 0  # negative index = CP padding row
        v = tl.load(X + tl.maximum(src, 0) * D + cols, mask=mask & keep, other=0.0)
        tl.store(Y + row.to(tl.int64) * D + cols, v, mask=mask)

    def _move_rows(x, idx, out_rows):
        """Write `x` rows into destination order `idx` in one pass."""
        d = x.shape[-1]
        if d <= 0 or d > 8192 or (d & (d - 1)) or idx.numel() != out_rows:
            return None
        if not x.is_contiguous():
            return None
        y = torch.empty((out_rows, d), dtype=x.dtype, device=x.device)
        _cp_row_move_kernel[(out_rows,)](x, y, idx, d, d)
        move["n"] += 1
        if move["n"] % 256 == 1:
            print(f"[CP-move] engaged n={move['n']} rows={out_rows} D={d}", flush=True)
        return y

    pad_cache = {}

    def _write_receipt(x, gathered_rows):
        """Per-rank audit receipt (same protocol as the MetaInfer harness)."""
        try:
            import json
            import pathlib

            from sglang.srt.runtime_context import get_parallel

            rk = int(get_parallel().tp_rank)
            d = pathlib.Path(os.environ.get("METAINFER_GLM_FLASH_CP_MOVE_LOG_DIR", "/root/.cache/cp_move"))
            d.mkdir(parents=True, exist_ok=True)
            (d / f"rank{rk}.json").write_text(
                json.dumps(
                    {
                        "rank": rk,
                        "status": "PASS_ALL_BITS",
                        "shape": list(x.shape),
                        "gathered_rows": gathered_rows,
                        "engaged": move["n"],
                    }
                )
            )
            print(
                f"[CP-move] PASS_ALL_BITS rank={rk} shape={list(x.shape)} "
                f"gathered_rows={gathered_rows}",
                flush=True,
            )
        except Exception:
            pass

    def _inv_padded(n, out_rows, cp):
        """Sequence -> CP(rank-major) index over the *padded* destination.

        Upstream writes `padded[:n] = x`, zeroes the tail, then
        `padded.reshape(-1, cp, D).transpose(0, 1).flatten(0, 1)`, i.e.
        `dst[r*R + t] = padded[t*cp + r]` with `R = out_rows // cp`. Rows whose
        source index lands past `n` are CP padding and must come out zero --
        encoded here as -1 so the kernel writes zeros (this is the case the MetaInfer
        report covers and our fold does not: ragged batches).
        """
        key = (n, out_rows, cp)
        got = pad_cache.get(key)
        if got is not None:
            return got
        R = out_rows // cp
        d = torch.arange(out_rows, device="cuda")
        src = (d % R) * cp + (d // R)
        src = torch.where(src < n, src, torch.full_like(src, -1)).to(torch.int32)
        pad_cache[key] = src
        return src

    def _seq_move(hidden_states, forward_batch):
        try:
            ok = (
                hidden_states.dim() == 2
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.stride(-1) == 1
                and is_interleave_extend(forward_batch)
            )
        except Exception:
            ok = False
        if not ok:
            return None
        got = _cp_regular_maps(hidden_states.shape[0], forward_batch.attn_cp_metadata)
        if got is None:
            return None
        moved = _move_rows(hidden_states, got[0], hidden_states.shape[0])
        if moved is None:
            return None
        if move["check"]:
            ref = _CP_LAYOUT["orig_to_seq"](hidden_states, forward_batch)
            if not torch.equal(moved.view(torch.uint8), ref.view(torch.uint8)):
                move["bad"] += 1
                print("[CP-move] MISMATCH fwd -> upstream", flush=True)
                return ref
        return moved

    def _inter_move(hidden_states, forward_batch, gathered_rows):
        try:
            from sglang.srt.runtime_context import get_parallel

            cp = int(get_parallel().attn_cp_size)
            ok = (
                hidden_states.dim() == 2
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.stride(-1) == 1
                and is_interleave_extend(forward_batch)
                and 0 < hidden_states.shape[0] <= gathered_rows
                and getattr(forward_batch.attn_cp_metadata, "gather_index", None)
                is None
            )
        except Exception:
            ok = False
            cp = 1
        if not ok or cp <= 1 or gathered_rows % cp:
            return None
        idx = _inv_padded(hidden_states.shape[0], gathered_rows, cp)
        moved = _move_rows(hidden_states, idx, gathered_rows)
        if moved is None:
            return None
        if move["check"]:
            ref = _CP_LAYOUT["orig_to_inter"](
                hidden_states, forward_batch, gathered_rows
            )
            # Bit-exact like the MetaInfer harness: raw-byte compare + receipt.
            if not torch.equal(moved.view(torch.uint8), ref.view(torch.uint8)):
                move["bad"] += 1
                print("[CP-move] MISMATCH inv -> upstream", flush=True)
                return ref
            move["ok"] += 1
            if move["ok"] == 1:
                _write_receipt(hidden_states, gathered_rows)
        return moved

    _CP_LAYOUT["seq_move"] = _seq_move
    _CP_LAYOUT["inter_move"] = _inter_move
    _CP_LAYOUT["move"] = True
    print(
        "[CP-move] hook installed (one-pass reorder, "
        f"byte_check={'on' if move['check'] else 'off'})",
        flush=True,
    )


def _install_cp_fold():
    """Fold the two per-KDA-layer CP order conversions into our own fp8 quant.

    See the design block above `_install_kda_fp8`. Inert unless
    `METAINFER_GLM_FLASH_CP_PERMUTATION_MODE=all` AND the fp8 projection path is active; whatever it
    declines goes to `_install_cp_move()` (if enabled) or to upstream.
    """
    import os

    if os.environ.get("METAINFER_GLM_FLASH_CP_PERMUTATION_MODE", "0").strip().lower() not in (
        "1",
        "all",
        "on",
        "true",
    ):
        return
    if not (_CP_PERM["qkv_on"] and _CP_PERM["o_on"]):
        print(
            "[CP-perm] not installed: needs METAINFER_GLM_FLASH_KDA_FP8_MODE=all (qkv+o) so both "
            "conversions have a quant to ride in",
            flush=True,
        )
        return
    if not _install_cp_layout():
        return

    import torch
    import triton
    import triton.language as tl

    is_interleave_extend = _CP_LAYOUT["is_interleave_extend"]
    G = 128

    @triton.jit
    def _perm_quant_kernel(
        X, IDX, Q, S_, K: tl.constexpr, G: tl.constexpr, SS: tl.constexpr
    ):
        # One program per output row: read source row idx[row] (the permutation),
        # quantise in 128-wide groups along the row, write row `row`.
        row = tl.program_id(0)
        src = tl.load(IDX + row).to(tl.int64)
        cols = tl.arange(0, K)
        v = tl.load(X + src * K + cols).to(tl.float32)
        v2 = tl.reshape(v, (K // G, G))
        amax = tl.max(tl.abs(v2), axis=1)
        sc = tl.maximum(amax / 448.0, 1e-12)
        q = tl.reshape(v2 / sc[:, None], (K,)).to(tl.float8e4nv)
        tl.store(Q + row.to(tl.int64) * K + cols, q)
        # Column-major scales (stride(0) == 1) -- the layout the pre-quantised
        # branch of cutlass_w8a8_block_fp8_linear_with_fallback requires.
        tl.store(S_ + tl.arange(0, K // G) * SS + row, sc)

    st = {"seq": None, "inv": None, "o_done": False, "n": 0}

    def _quant(x, role):
        idx = st["seq"] if role == "qkv" else st["inv"]
        if idx is None:
            return None
        rows, k = x.shape
        if idx.numel() != rows or k % G:
            return None
        if not x.is_contiguous():
            x = x.contiguous()
        q = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=x.device)
        sc = torch.empty((k // G, rows), dtype=torch.float32, device=x.device).T
        _perm_quant_kernel[(rows,)](x, idx, q, sc, k, G, rows)
        if role == "o":
            st["o_done"] = True
        st["n"] += 1
        if st["n"] % 256 == 1:
            print(f"[CP-perm] engaged role={role} rows={rows} K={k}", flush=True)
        return q, sc

    def _seq_fold(hidden_states, forward_batch):
        st["seq"] = st["inv"] = None
        st["o_done"] = False
        try:
            ok = (
                hidden_states.dim() == 2
                and hidden_states.shape[-1] == _CP_PERM_WIDTH
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.shape[0] >= _CP_PERM["min_tok"]
                and is_interleave_extend(forward_batch)
            )
        except Exception:
            ok = False
        if not ok:
            return None
        got = _cp_regular_maps(hidden_states.shape[0], forward_batch.attn_cp_metadata)
        if got is None:
            return None
        st["seq"], st["inv"] = got
        # Not permuted here: the qkv projection's quant reads rows in sequence
        # order, so its output is already sequence-ordered.
        return hidden_states

    def _inter_fold(hidden_states, forward_batch, gathered_rows):
        done = st["o_done"]
        st["seq"] = st["inv"] = None
        st["o_done"] = False
        if not done:
            return None
        # o_proj's quant applied the inverse permutation, so its output is
        # already in rank-major (collective) order.
        return hidden_states

    _CP_LAYOUT["seq_fold"] = _seq_fold
    _CP_LAYOUT["inter_fold"] = _inter_fold
    _CP_LAYOUT["fold"] = True
    _CP_PERM["quant"] = _quant
    print(
        "[CP-perm] hook installed (order conversions folded into the fp8 quant)",
        flush=True,
    )


_CAT_STATE = {"il": False, "db": False, "stats": {"ag": 0, "mla": 0, "db": 0}}


def _install_cp_noop_cat_db():
    """Patch the DSA backend's zero-width `cat` (retried until importable)."""
    if _CAT_STATE["db"]:
        return True
    try:
        from sglang.srt.layers.attention import dsa_backend as _db
    except Exception:
        return False
    if getattr(_db, "_noop_cat_patched", False):
        _CAT_STATE["db"] = True
        return True

    stats = _CAT_STATE["stats"]
    orig = _db._cat

    def _cat(ts, dim=-1):
        keep = [t for t in ts if t is not None]
        if len(keep) > 1:
            d = dim if dim >= 0 else dim + keep[0].dim()
            if any(t.shape[d] == 0 for t in keep):
                keep = [t for t in keep if t.shape[d] != 0]
        if len(keep) == 1:
            stats["db"] += 1
            if stats["db"] % 256 == 1:
                print(f"[CP-cat] no-op cat skipped (dsa n={stats['db']})", flush=True)
            return keep[0]
        return orig(ts, dim=dim)

    _db._cat = _cat
    _db._noop_cat_patched = True

    # `kernels.ops.attention.utils.concat_mla_absorb_q_general` ends in a plain
    # `torch.cat([q_nope, q_rope], -1)` and `dsa_backend` bound it at import
    # time, so both namespaces get the wrapper. NOTE (measured, do not repeat the
    # mistake): for this NoPE model the operand *is* zero-width (324 us per call,
    # 11 DSA layers per 16K pass) but the cat is **not** a removable copy -- it
    # materialises the packed stride layout the DSA kernel's ABI asserts
    # (`q_fp8 strides[2] ... expected: 131072`), so the bypass only fires when the
    # surviving operand is already contiguous in that layout. It stays as a
    # safety net; the prefill path keeps the cat.
    try:
        from sglang.kernels.ops.attention import utils as _au

        orig_cmq = _au.concat_mla_absorb_q_general

        def _cmq(q_nope, q_rope, out=None):
            if out is not None:
                return orig_cmq(q_nope, q_rope, out=out)
            # Prefill only, and only when dropping the empty operand keeps the
            # layout the DSA kernel's packed ABI expects. The decode graph requires
            # concatenated strides and falls back to torch.cat.
            if (
                (q_rope is None or q_rope.shape[-1] == 0)
                and q_nope.shape[0] >= 1024
                and q_nope.is_contiguous()
            ):
                stats["db"] += 1
                if stats["db"] % 256 == 1:
                    print(
                        f"[CP-cat] no-op cat skipped (dsa n={stats['db']})",
                        flush=True,
                    )
                return q_nope
            if q_rope is None:
                return q_nope
            return orig_cmq(q_nope, q_rope)

        _au.concat_mla_absorb_q_general = _cmq
        if hasattr(_db, "concat_mla_absorb_q_general"):
            _db.concat_mla_absorb_q_general = _cmq
        print(
            "[CP-cat] concat_mla_absorb_q_general no-op filter installed",
            flush=True,
        )
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[CP-cat] q-concat filter skipped ({exc})", flush=True)

    print("[CP-cat] dsa_backend._cat no-op filter installed", flush=True)
    _CAT_STATE["db"] = True
    return True


def _install_cp_noop_cat():
    """Drop the zero-width `cat`s (NoPE). Lossless, independent of the fold.

    `METAINFER_GLM_FLASH_ENABLE_CP_CONCAT_ELISION=off` restores upstream's copies
    independently of the CP permutation and movement options.
    """
    import os

    import torch  # noqa: F401  (used by the strategy wrappers below)

    if os.environ.get("METAINFER_GLM_FLASH_ENABLE_CP_CONCAT_ELISION", "1").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return
    if not _install_cp_layout():
        return

    _il = _CP_LAYOUT["il"]
    stats = _CAT_STATE["stats"]

    if not _CAT_STATE["il"]:
        _orig_ag_kv = _il.InterleaveCPStrategy.all_gather_dsa_trtllm_fp8_kv
        _orig_mla = _il.InterleaveCPStrategy.materialize_full_mla_kv

        def _ag_kv(self, forward_batch, k, k_rope):
            if k_rope is not None and k_rope.shape[-1] == 0:
                kv_lora = k.shape[-1]
                kv = k.contiguous().view(torch.uint8)
                full = self.gather_kv_cache(
                    kv, forward_batch, torch.cuda.current_stream()
                ).view(k.dtype)
                stats["ag"] += 1
                if stats["ag"] % 256 == 1:
                    print(
                        f"[CP-cat] no-op cat skipped (ag) n={stats['ag']}", flush=True
                    )
                return full.split((kv_lora, 0), dim=-1)
            return _orig_ag_kv(self, forward_batch, k, k_rope)

        def _mla(self, forward_batch, layer, k_nope, k_rope):
            if k_rope is not None and k_rope.shape[-1] == 0:
                kv_lora = k_nope.shape[-1]
                latent = k_nope.squeeze(1).contiguous()
                full = self.gather_kv_cache(
                    latent, forward_batch, torch.cuda.current_stream()
                )
                stats["mla"] += 1
                if stats["mla"] % 256 == 1:
                    print(
                        f"[CP-cat] no-op cat skipped (mla) n={stats['mla']}", flush=True
                    )
                return (
                    full[..., :kv_lora].unsqueeze(1),
                    full[..., kv_lora:].unsqueeze(1),
                )
            return _orig_mla(self, forward_batch, layer, k_nope, k_rope)

        _il.InterleaveCPStrategy.all_gather_dsa_trtllm_fp8_kv = _ag_kv
        _il.InterleaveCPStrategy.materialize_full_mla_kv = _mla
        _CAT_STATE["il"] = True

    _install_cp_noop_cat_db()
    _CP_LAYOUT["try_cat_db"] = _install_cp_noop_cat_db
    _CP_LAYOUT["cat"] = True


_install_cp_fold()
_install_cp_move()
_install_cp_noop_cat()

# Optional CP8 KDA projection ownership.
import os as _metainfer_owner_os
if _metainfer_owner_os.environ.get("METAINFER_GLM_FLASH_ENABLE_KDA_OWNER", "0") == "1":
    import importlib.util as _metainfer_owner_util
    _metainfer_owner_spec = _metainfer_owner_util.spec_from_file_location("kda_owner_hook", "/opt/meta-infer/glm_flash/kda_owner_hook.py")
    _metainfer_owner_mod = _metainfer_owner_util.module_from_spec(_metainfer_owner_spec)
    _metainfer_owner_spec.loader.exec_module(_metainfer_owner_mod)
    _metainfer_owner_mod.install(globals())
