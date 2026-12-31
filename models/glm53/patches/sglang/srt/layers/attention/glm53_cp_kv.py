"""SM120 GLM CP4: move the existing FP8 cache quantizer before KV gather.

Only equal 8192-token eager target-prefill shards are eligible. The ordinary
BF16 tensors remain valid RadixAttention arguments; a per-batch, single-use
handoff carries the exact cache bytes to the existing paged write operation.
"""
import logging
import os

FLAG = "METAINFER_GLM53_ENABLE_CP_FP8_KV_ALL_GATHER"
_SLOT = "_glm53_cp_packed_kv"
logger = logging.getLogger(__name__)
_LOGGED = False


def enabled():
    value = os.environ.get(FLAG, "0").lower()
    if value not in ("0", "1", "false", "true"):
        raise ValueError(f"{FLAG} must be 0/1/false/true")
    return value in ("1", "true")


def supported(s):
    expected = dict(model_type="glm_moe_dsa", role="prefill", tp=4, cp=4,
                    dp=1, dcp=1, ep=4, backend="flashinfer_sparse_mla",
                    pool_supported=True, target=True, eager=True, lora=False,
                    tbo=False, sm=(12, 0), total_rows=8192,
                    rank_rows=[2048]*4, local_rows=2048, bf16=True,
                    nope_dim=512, rope_dim=64, contiguous=True)
    return all(s.get(k) == v for k, v in expected.items())


def stash(batch, layer_id, original, packed):
    if getattr(batch, _SLOT, None) is not None:
        raise RuntimeError("KV handoff would overwrite unconsumed bytes")
    # Retaining original prevents allocator pointer reuse before consumption.
    setattr(batch, _SLOT, (layer_id, original, packed))


def consume(batch, layer_id, original, *, backend, save):
    slot = getattr(batch, _SLOT, None)
    if slot is None:
        return None
    previous_layer, previous_input, packed = slot
    if (previous_layer != layer_id or original is None
            or previous_input.data_ptr() != original.data_ptr()
            or previous_input.shape != original.shape
            or previous_input.stride() != original.stride()
            or previous_input.dtype != original.dtype
            or previous_input.device != original.device
            or backend != "flashinfer_sparse_mla" or not save):
        raise RuntimeError("KV handoff layer/input/backend mismatch")
    delattr(batch, _SLOT)
    return packed


# Parse at import, so malformed configuration fails before serving.
_ENABLED = enabled()


def prepare(attention, batch, k_nope, k_rope, strategy):
    if not _ENABLED:
        return False
    import torch
    from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache_separate
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
    from sglang.srt.runtime_context import get_parallel, get_server_args, process_model_config

    if not k_nope.is_cuda or not batch.forward_mode.is_context_parallel_extend():
        return False
    backend = get_attn_backend()
    pool = backend.token_to_kv_pool
    p, args = get_parallel(), get_server_args()
    meta = batch.attn_cp_metadata
    settings = dict(
        model_type=process_model_config().hf_config.model_type,
        role=args.disaggregation_mode, tp=p.tp_size, cp=p.attn_cp_size,
        dp=p.attn_dp_size, dcp=p.attn_dcp_size, ep=p.moe_ep_size,
        backend=getattr(backend, "dsa_prefill_impl", None),
        pool_supported=(type(pool) is DSATokenToKVPool
                        and ((pool.dsa_kv_cache_store_fp8 and pool.kv_cache_dim == 656)
                             or pool.dsa_kv_cache_store_glm_fp4)
                        and not pool.write_loc_is_dcp_resolved
                        and not getattr(backend, "use_mha", True)),
        target=not attention.is_nextn,
        eager=not (get_is_capture_mode() or torch.cuda.is_current_stream_capturing()
                   or torch.is_grad_enabled()),
        lora=bool(args.enable_lora), tbo=bool(args.enable_two_batch_overlap),
        sm=torch.cuda.get_device_capability(k_nope.device),
        total_rows=int(meta.total_seq_lens),
        rank_rows=meta.per_rank_logical_token or meta.per_rank_actual_token,
        local_rows=k_nope.shape[0], bf16=k_nope.dtype == torch.bfloat16,
        nope_dim=k_nope.shape[-1],
        rope_dim=0 if k_rope is None else k_rope.shape[-1],
        contiguous=k_nope.is_contiguous(),
    )
    if not supported(settings):
        return False
    if k_nope.ndim != 3 or k_nope.shape[1] != 1:
        return False
    if getattr(batch, _SLOT, None) is not None:
        raise RuntimeError("KV handoff remains before the next collective")
    if pool.dsa_kv_cache_store_glm_fp4:
        from sglang.kernels.ops.kvcache.glm_fp4_cache import pack_rows

        local = pack_rows(k_nope, k_rope)
    else:
        local_nope, local_rope = quantize_k_cache_separate(k_nope, k_rope)
        local = torch.cat((local_nope, local_rope), dim=-1)
    packed = strategy.gather_kv_cache(local, batch, torch.cuda.current_stream())
    stash(batch, attention.attn_mqa.layer_id, k_nope, packed)
    global _LOGGED
    if not _LOGGED:
        logger.info("GLM53_CP_KV engaged: %d-byte rows", local.shape[-1])
        _LOGGED = True
    return True
