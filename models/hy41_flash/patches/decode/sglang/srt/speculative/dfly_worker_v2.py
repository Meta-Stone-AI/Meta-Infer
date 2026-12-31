from typing import Optional
import os
import logging

import torch

from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.runtime_context import get_exec, get_schedule, get_spec
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import (
    apply_dflash_verify_logits_adjustments,
    commit_accept,
    compute_dflash_sampling_correct_drafts_and_bonus,
    is_dflash_sampling_verify_available,
)
from sglang.srt.speculative.dfly_utils import DFlyRequestState
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite


def _plain_greedy(batch):
    if batch.return_logprob or batch.has_grammar:
        return False
    info = batch.sampling_info
    if info is None:
        return True
    pen = info.penalizer_orchestrator
    return (
        info.is_all_greedy
        and not info.has_custom_logit_processor
        and not (pen is not None and pen.is_required)
        and getattr(info, "acc_linear_penalties", None) is None
        and info.grammar_mask is None
        and info.logit_bias is None
        and info.sampling_mask_batch_indices is None
    )


class DFlyWorkerV2(BaseSpecWorker):
    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        super().__init__()
        self.server_args = server_args
        self._target_worker = target_worker
        self._draft_worker = None
        self.model_runner = target_worker.model_runner
        self.device = self.model_runner.device
        self.dfly = self.model_runner.model.dfly
        if self.dfly is None:
            raise ValueError("DFLY requires a target model with a bundled DFly draft")
        self.dfly_config = self.dfly.dfly_config
        self.block_size = int(get_spec().speculative_num_draft_tokens)
        if self.block_size != self.dfly_config.block_size:
            raise ValueError("DFly draft and verify block sizes disagree")
        self._tp_sync = SpecTpSync(get_dp_tp_group())
        self._block_offsets = torch.arange(self.block_size, dtype=torch.int64, device=self.device)
        self._max_rows = self._max_verify_rows()
        self._topk_capture = self._bind_topk_capture()
        self.state: Optional[DFlyRequestState] = None
        self._pd_epochs = {} if os.getenv("METAINFER_HY41_FLASH_PD_DFLY") == "1" else None
        self._pd_count = 0
        self._pd_audit = os.getenv("METAINFER_HY41_FLASH_PD_AUDIT") == "1"

    def _max_verify_rows(self) -> int:
        graph = get_exec().graph.cuda_graph_config
        graph_bs = graph.decode.max_bs if graph is not None else None
        max_bs = max(graph_bs or 0, get_schedule().max_running_requests or 0, 1)
        return max_bs * self.block_size

    def _bind_topk_capture(self) -> torch.Tensor:
        config = self.dfly_config
        capture = torch.full(
            (config.num_layers, self._max_rows, config.target_index_topk),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        model = self.model_runner.model.model
        for i, layer_id in enumerate(config.target_index_layers):
            indexer = model.layers[layer_id].self_attn.indexer
            indexer.dfly_topk_capture = capture[i]
        hasher = model.engram_hasher
        if hasher is not None:
            hasher.verify_recent = torch.zeros(
                (self._max_rows, hasher.max_ngram_size - 1),
                dtype=torch.int64,
                device=self.device,
            )
        return capture

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ):
        super().alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )
        config = self.dfly_config
        self.state = DFlyRequestState(
            pool_size=req_to_token_pool.req_to_token.shape[0],
            hidden_size=self.model_runner.model_config.hidden_size,
            num_layers=config.num_layers,
            target_topk=config.target_index_topk,
            dtype=self.model_runner.dtype,
            device=self.device,
        )
        self.dfly.bind_buffers(
            state=self.state,
            draft_rows=torch.full(
                (config.num_layers, self._max_rows, config.draft_index_topk),
                -1,
                dtype=torch.int32,
                device=self.device,
            ),
            draft_counts=torch.zeros(self._max_rows, dtype=torch.int32, device=self.device),
            candidates_out=torch.zeros(self._max_rows, dtype=torch.int64, device=self.device),
        )

    def init_attention_backends(self):
        if not isinstance(self.model_runner.attn_backend, DeepseekSparseAttnBackend):
            raise ValueError("DFLY requires the DSA attention backend")

    def init_cuda_graphs(self):
        # PD target only. Keep the scheduler reservation and all request-indexed
        # DFLY buffers at the original W5 high-water mark. SGLang Eagle v2 uses
        # one target backend and one graph runner per verification width.
        super().init_cuda_graphs()
        import msgspec
        from sglang.srt.model_executor.runner import DecodeCudaGraphRunner
        from sglang.srt.runtime_context import get_context

        mr = self.model_runner
        cfg5 = self.dfly_config
        run5 = mr.decode_cuda_graph_runner
        if (
            self._pd_epochs is None
            or self.block_size != 5
            or cfg5.draft_index_topk != ((cfg5.target_index_topk + 3 + 127) // 128) * 128
            or run5 is None
            or run5.captured_req_width != 5
            or list(run5.capture_bs)
            != [
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                14,
                16,
                18,
                20,
                22,
                24,
                26,
                28,
                30,
                32,
                36,
                40,
                42,
                44,
                48,
            ]
            or self._max_rows < 240
        ):
            raise RuntimeError("unexpected DFLY PD W5 target or graph sizes")
        cfg3 = msgspec.structs.replace(cfg5, block_size=3)
        offsets5 = self._block_offsets
        self._pd_widths = {5: (cfg5, offsets5, mr.attn_backend, run5)}
        self._pd_changes = 0
        self._pd_wide = False
        self._pd_window = []
        self._pd_committed = self._pd_slots = self._pd_skip = 0
        saved = mr.init_new_workspace
        if get_spec().speculative_num_draft_tokens != 5:
            raise RuntimeError("PD W5 high water required")
        try:
            get_context().override("adaptive_spec.capture_override", speculative_num_draft_tokens=3)
            attn3 = mr._get_attention_backend(init_new_workspace=True)
            if attn3.speculative_num_draft_tokens != 3:
                raise RuntimeError("PD W3 attention state not initialized")
            self.dfly.dfly_config = cfg3
            mr.attn_backend = attn3
            run3 = DecodeCudaGraphRunner(
                mr,
                attn_backend=attn3,
                speculative_num_draft_tokens=3,
            )
            if (
                run3.captured_req_width != 3
                or max(run3.capture_bs) != 48
                or 13 not in run3.capture_bs
                or self._max_rows < 3 * max(run3.capture_bs)
            ):
                raise RuntimeError("PD W3 graph coverage incomplete")
            self._pd_widths[3] = (cfg3, offsets5[:3], attn3, run3)
            # Report only actually captured sizes, combined across both runners.
            mr.decode_cuda_graph_capture_bs = sorted(set(run5.capture_bs) | set(run3.capture_bs))
        finally:
            mr.init_new_workspace = saved
            self.dfly.dfly_config = cfg5
            mr.attn_backend = self._pd_widths[5][2]
            get_context().override("adaptive_spec.capture_restore", speculative_num_draft_tokens=5)
        logging.getLogger(__name__).debug(
            f"HY4_SWITCH ready w5={run5.capture_bs} w3={run3.capture_bs} "
            f"free_mib={torch.cuda.mem_get_info()[0] // 1048576}"
        )

    def on_verify_complete_cpu(self, num_correct_drafts_per_req, batch_size=0):
        # Called by the scheduler for each settled verify step, after D2H.
        # Each TP rank processes the same accepted tokens in the same order.
        # No device query, extra synchronization, input length or benchmark ID.
        if batch_size <= 4 or self._pd_skip:
            self._pd_skip = max(0, self._pd_skip - 1)
            return
        n = len(num_correct_drafts_per_req)
        if not n:
            return
        tokens = n + sum(num_correct_drafts_per_req)
        self._pd_window.append((tokens, n))
        self._pd_committed += tokens
        self._pd_slots += n
        if len(self._pd_window) < 24:
            return
        if len(self._pd_window) > 24:
            old, rows = self._pd_window.pop(0)
            self._pd_committed -= old
            self._pd_slots -= rows
        # W3 and W5 have different ceilings. Evaluate actual tokens per slot.
        if self.block_size == 3:
            self._pd_wide = 100 * self._pd_committed >= 260 * self._pd_slots
        else:
            self._pd_wide = 100 * self._pd_committed >= 345 * self._pd_slots

    def _select_pd_width(self, bs: int):
        # All TP ranks see the same logical batch. Change only before verify.
        # Slots, bootstrap epochs and committed hidden/top-k state remain live.
        # GenerationBatchResult carries the stride of this particular step.
        if bs <= 4:
            self._pd_wide = False
        width = 5 if bs <= 4 or self._pd_wide else 3
        if self.block_size == width:
            return
        cfg, offsets, attn, graph = self._pd_widths[width]
        self.model_runner.attn_backend = attn
        self.model_runner.decode_cuda_graph_runner = graph
        self._block_offsets = offsets
        self.dfly_config = self.dfly.dfly_config = cfg
        self.block_size = width
        self._pd_changes += 1
        self._pd_window.clear()
        self._pd_committed = self._pd_slots = 0
        # Discard the outstanding result of the previous width (overlap),
        # and the cold-start step of newly admitted rows.
        self._pd_skip = 2
        if self._pd_changes <= 20 or self._pd_changes % 32 == 0:
            logging.getLogger(__name__).debug(f"HY4_SWITCH change={self._pd_changes} bs={bs} width={width}")

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        grammar_barrier=None,
        pp_proxy_tensors=None,
    ) -> GenerationBatchResult:
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            return self._forward_prefill(batch, on_publish)
        if batch.forward_mode.is_idle():
            return self._forward_idle(on_publish)
        return self._forward_decode(batch, on_publish)

    def _forward_prefill(self, batch: ScheduleBatch, on_publish):
        result = self.target_worker.forward_batch_generation(
            batch, capture_hidden_mode=CaptureHiddenMode.LAST
        )
        result.new_seq_lens = batch.seq_lens
        if on_publish is not None:
            on_publish(result.new_seq_lens)
        if batch.forward_mode.is_idle():
            result.next_draft_input = DFlashDraftInputV2.create_idle_input(device=self.device)
            return result
        logits_output = result.logits_output
        bs = batch.batch_size()
        self.state.write(
            req_pool_indices=batch.req_pool_indices,
            hidden=logits_output.hidden_states[:bs],
            topk=self._topk_capture[:, :bs],
        )
        logits_output.hidden_states = None
        result.next_draft_input = make_draft_input_v2(
            bonus_tokens=result.next_token_ids, new_seq_lens=batch.seq_lens
        )
        return result

    def _forward_idle(self, on_publish):
        next_draft_input = make_draft_input_v2(
            bonus_tokens=torch.empty((0,), dtype=torch.int64, device=self.device),
            new_seq_lens=torch.empty((0,), dtype=torch.int64, device=self.device),
        )
        if on_publish is not None:
            on_publish(next_draft_input.new_seq_lens)
        return GenerationBatchResult(
            logits_output=None,
            next_token_ids=torch.empty((0,), dtype=torch.int64, device=self.device),
            accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=self.block_size,
            new_seq_lens=next_draft_input.new_seq_lens,
        )

    def _pd_bootstrap(self, batch):
        # The CPU pool generations are monotonic across row reuse and cache flush.
        # Do all writes outside graph capture on the worker forward stream.
        pool = self.model_runner.req_to_token_pool
        ids = batch.req_pool_indices_cpu
        seen = self._pd_epochs
        epochs = pool.req_generation[ids].tolist()
        fresh = []
        for i, (slot, generation) in enumerate(zip(ids.tolist(), epochs, strict=True)):
            if seen.get(slot) != generation:
                fresh.append(i)
                seen[slot] = generation
        if not fresh:
            return None
        # Remove every stale physical slot before draft_into_verify runs. Even
        # with empty history each query sees the (causal) current verify block.
        on_device = torch.tensor(fresh, device="cpu", dtype=torch.long, pin_memory=True)
        new_rows = on_device.to(device=batch.req_pool_indices.device, non_blocking=True)
        slots = batch.req_pool_indices.index_select(0, new_rows)
        self.state.hidden.index_fill_(0, slots, 0)
        self.state.topk.index_fill_(1, slots, -1)
        self._pd_count += len(fresh)
        if self._pd_audit or self._pd_count == len(fresh):
            logging.getLogger(__name__).info(
                "METAINFER_HY41_FLASH_PD_BOOT rows=%d batch=%d total=%d",
                len(fresh),
                len(epochs),
                self._pd_count,
            )
        return new_rows

    def _forward_decode(self, batch: ScheduleBatch, on_publish):
        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError("DFLY expects DFlashDraftInputV2 on the running batch")
        batch.seq_lens.record_stream(torch.cuda.current_stream())
        bs = len(batch.seq_lens)
        self._select_pd_width(bs)
        width = self.block_size
        prefix_lens = batch.seq_lens
        fresh = self._pd_bootstrap(batch) if self._pd_epochs is not None else None
        verify_forward_batch = self._prepare_verify(batch, draft_input)
        target_out = self.target_worker.forward_batch_generation(
            batch=None, forward_batch=verify_forward_batch, is_verify=True
        )
        logits_output = target_out.logits_output
        candidates = self.dfly.candidates_out[: bs * width].view(bs, width)
        lp = self.model_runner.model.logits_processor
        partial = lp.is_deferred_shard(logits_output.next_token_logits)
        if partial and _plain_greedy(batch) and not self._pd_audit:
            target = lp.deferred_argmax(logits_output.next_token_logits).view_as(candidates)
            self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_GREEDY, target)
            num_correct_drafts, bonus = compute_dflash_correct_drafts_and_bonus(
                candidates=candidates, target_predict=target
            )
            if not hasattr(self, "_top1_seen"):
                logging.getLogger(__name__).debug(
                    "HY4_TARGET_TOP1 %s", (tuple(logits_output.next_token_logits.shape),)
                )
                self._top1_seen = True
            logits_output.next_token_logits = None
        else:
            if partial:
                logits_output.next_token_logits = lp.finish_deferred_gather(logits_output.next_token_logits)
                if not hasattr(self, "_gather_seen"):
                    logging.getLogger(__name__).debug(
                        "HY4_TARGET_FALLBACK %s", (tuple(logits_output.next_token_logits.shape),)
                    )
                    self._gather_seen = True
            num_correct_drafts, bonus = self._accept(
                batch, draft_input, candidates, logits_output.next_token_logits
            )
        if fresh is not None:
            # The first target-picked token is candidate[1] when accepted,
            # otherwise bonus. Keep it exactly, including for sampled requests.
            # Do not trust any other draft on a newly admitted row.
            first = torch.where(num_correct_drafts > 0, candidates[:, 1], bonus)
            bonus = bonus.clone()
            bonus.index_copy_(0, fresh, first.index_select(0, fresh).to(bonus.dtype))
            num_correct_drafts = num_correct_drafts.clone()
            num_correct_drafts.index_fill_(0, fresh, 0)
        out_tokens, commit_lens = commit_accept(candidates, num_correct_drafts, bonus)
        if fresh is not None and self._pd_audit:
            assert (commit_lens.index_select(0, fresh) == 1).all().item()
            assert torch.equal(out_tokens[:, 0].index_select(0, fresh), first.index_select(0, fresh))
            if batch.sampling_info is None or batch.sampling_info.is_all_greedy:
                pred = logits_output.next_token_logits.view(bs, width, -1)[:, 0].argmax(-1)
                assert torch.equal(pred.index_select(0, fresh), first.index_select(0, fresh))
        new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
        if on_publish is not None:
            on_publish(new_seq_lens)
        if batch.return_logprob:
            compute_spec_logprobs(batch, logits_output, out_tokens.reshape(-1), chain_stride=width)
        source_rows = torch.arange(bs, device=self.device) * width + num_correct_drafts
        self._commit_state(batch, logits_output.hidden_states, source_rows)
        logits_output.hidden_states = None
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=out_tokens.reshape(-1),
            accept_lens=commit_lens,
            can_run_cuda_graph=target_out.can_run_cuda_graph,
            next_draft_input=make_draft_input_v2(bonus_tokens=bonus, new_seq_lens=new_seq_lens),
            speculative_num_draft_tokens=width,
            new_seq_lens=new_seq_lens,
            routed_experts_output=target_out.routed_experts_output,
            indexer_topk_output=target_out.indexer_topk_output,
            kv_weight_version_record=target_out.kv_weight_version_record,
        )

    def _prepare_verify(self, batch: ScheduleBatch, draft_input: DFlashDraftInputV2) -> ForwardBatch:
        bs = len(batch.seq_lens)
        width = self.block_size
        block_ids = torch.full(
            (bs, width),
            self.dfly_config.mask_token_id,
            dtype=torch.int64,
            device=self.device,
        )
        block_ids[:, 0] = draft_input.bonus_tokens
        positions = batch.seq_lens.to(torch.int64)[:, None] + self._block_offsets
        batch.out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=self.model_runner.req_to_token_pool.req_to_token,
            start_offset=batch.seq_lens,
            end_offset=batch.seq_lens + width,
            batch_size=bs,
            draft_token_num=width,
            device=self.device,
        )
        verify_input = DFlashVerifyInput(
            draft_token=block_ids.view(-1),
            positions=positions.view(-1),
            draft_token_num=width,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        seq_lens_cpu, seq_lens_sum = batch.seq_lens_cpu, batch.seq_lens_sum
        if seq_lens_cpu is not None:
            batch.seq_lens_cpu = seq_lens_cpu + width
            batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
        elif draft_input.nxt_kv_lens_cpu is not None:
            batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
            batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)
        verify_forward_batch, _ = verify_input.prepare_for_verify(
            batch, self.target_worker, defer_metadata_init=True
        )
        batch.seq_lens_cpu, batch.seq_lens_sum = seq_lens_cpu, seq_lens_sum
        return verify_forward_batch

    def _accept(self, batch, draft_input, candidates, next_token_logits):
        sampling_info = batch.sampling_info
        if sampling_info is not None:
            apply_dflash_verify_logits_adjustments(
                next_token_logits=next_token_logits,
                sampling_info=sampling_info,
                draft_token_num=self.block_size,
            )
        if (
            sampling_info is not None
            and not sampling_info.is_all_greedy
            and is_dflash_sampling_verify_available()
        ):
            num_correct_drafts, bonus = compute_dflash_sampling_correct_drafts_and_bonus(
                candidates=candidates,
                next_token_logits=next_token_logits,
                sampling_info=sampling_info,
                max_top_k=draft_input.max_top_k,
                uniform_top_k_value=draft_input.uniform_top_k_value,
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, num_correct_drafts)
            self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, bonus)
            return num_correct_drafts, bonus
        target_predict = torch.argmax(next_token_logits, dim=-1).view(candidates.shape)
        self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_GREEDY, target_predict)
        return compute_dflash_correct_drafts_and_bonus(candidates=candidates, target_predict=target_predict)

    def _commit_state(self, batch, hidden_states, source_rows) -> None:
        self.state.write(
            req_pool_indices=batch.req_pool_indices,
            hidden=hidden_states[source_rows],
            topk=self._topk_capture[:, source_rows],
        )
        hasher = self.model_runner.model.model.engram_hasher
        if hasher is not None:
            hasher.commit_verify(batch.req_pool_indices, source_rows)
