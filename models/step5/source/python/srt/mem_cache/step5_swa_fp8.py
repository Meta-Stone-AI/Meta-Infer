from os import getenv as _step5_getenv
_step5_role = _step5_getenv("METAINFER_ROLE")
if _step5_role not in ("prefill", "decode"):
    raise RuntimeError("Step5 requires METAINFER_ROLE=prefill or METAINFER_ROLE=decode")

if _step5_role == "decode":
    from functools import lru_cache
    import logging

import os
import torch
import triton
import triton.language as tl
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, unwrap_write_loc
_HEAD_DIM = 192
FP8_HEAD_BYTES = 208
def fp8_swa_enabled():
    return os.environ.get("METAINFER_STEP5_ENABLE_SWA_KV_FP8") == "1"
def fp8_swa_workspace_bytes(batch_size, max_query, window_left, page_size, heads):
    pages = triton.cdiv(max_query + window_left + page_size - 1, page_size)
    return batch_size * pages * page_size * heads * _HEAD_DIM * 4
@triton.jit
def _store_fp8(
    key, value, locations, key_cache, value_cache,
    key_token_stride, key_head_stride, value_token_stride, value_head_stride,
    slot_count: tl.constexpr, heads: tl.constexpr, dim: tl.constexpr,
    packed_dim: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(locations + token).to(tl.int64)
    if (slot > 0) & (slot < slot_count):
        col = tl.arange(0, 256)
        mask = col < dim
        k = tl.load(
            key + token * key_token_stride + head * key_head_stride + col, mask, 0
        ).to(tl.float32)
        v = tl.load(
            value + token * value_token_stride + head * value_head_stride + col, mask, 0
        ).to(tl.float32)
        k_scale = tl.maximum(tl.max(tl.abs(k), 0), 1e-12) / 448.0
        v_scale = tl.maximum(tl.max(tl.abs(v), 0), 1e-12) / 448.0
        k_fp8 = tl.clamp(k / k_scale, -448.0, 448.0).to(tl.float8e4nv)
        v_fp8 = tl.clamp(v / v_scale, -448.0, 448.0).to(tl.float8e4nv)
        row = (slot * heads + head) * packed_dim
        tl.store(key_cache + row + col, k_fp8.to(tl.uint8, bitcast=True), mask)
        tl.store(value_cache + row + col, v_fp8.to(tl.uint8, bitcast=True), mask)
        tl.store((key_cache + row + dim).to(tl.pointer_type(tl.float32)), k_scale)
        tl.store((value_cache + row + dim).to(tl.pointer_type(tl.float32)), v_scale)

if _step5_role == "prefill":
    _RESTORE_SHAPE_ARGUMENTS = (
        "table_batch_stride",
        "table_page_stride",
        "length_stride",
        "table_width",
        "input_pages",
        "max_query",
        "output_pages_per_seq",
    )
    @triton.jit(
        do_not_specialize=_RESTORE_SHAPE_ARGUMENTS,
        do_not_specialize_on_alignment=_RESTORE_SHAPE_ARGUMENTS,
    )
    def _restore_fp8_pages(
        key_cache, value_cache, page_table, lengths, cu_query,
        key_out, value_out, table_out, lengths_out,
        table_batch_stride, table_page_stride, length_stride,
        table_width, input_pages,
        has_cu_query: tl.constexpr, max_query, window_left: tl.constexpr,
        output_pages_per_seq, page_size: tl.constexpr,
        heads: tl.constexpr, dim: tl.constexpr, packed_dim: tl.constexpr,
        rows_per_cta: tl.constexpr,
    ):
        seq_page = tl.program_id(0)
        row_block = tl.program_id(1)
        seq = tl.program_id(2)
        out_page = seq * output_pages_per_seq + seq_page
        length = tl.load(lengths + seq * length_stride)
        query_len = max_query
        if has_cu_query:
            query_len = tl.load(cu_query + seq + 1) - tl.load(cu_query + seq)
        first_page = 0
        if window_left >= 0:
            first_page = tl.maximum(length - query_len - window_left, 0) // page_size
        logical_page = first_page + seq_page
        page_start = logical_page * page_size
        valid = (logical_page < table_width) & (page_start < length)
        src_page = tl.load(
            page_table + seq * table_batch_stride + logical_page * table_page_stride,
            valid,
            0,
        ).to(tl.int64)

        if row_block == 0:
            tl.store(table_out + out_page, out_page)
            if seq_page == 0:
                tl.store(lengths_out + seq, length - first_page * page_size)

        row = row_block * rows_per_cta + tl.arange(0, rows_per_cta)
        col = tl.arange(0, 256)
        valid_row = (src_page > 0) & (src_page < input_pages)
        valid_row = valid_row & (page_start + row // heads < length)
        src = (src_page * page_size * heads + row) * packed_dim
        dest = (out_page * page_size * heads + row) * dim
        k_scale = tl.load(
            (key_cache + src + dim).to(tl.pointer_type(tl.float32)), valid_row, 0.0
        )
        v_scale = tl.load(
            (value_cache + src + dim).to(tl.pointer_type(tl.float32)), valid_row, 0.0
        )
        valid_elem = valid_row[:, None] & (col[None, :] < dim)
        k = tl.load(key_cache + src[:, None] + col[None, :], valid_elem, 0)
        v = tl.load(value_cache + src[:, None] + col[None, :], valid_elem, 0)
        k = k.to(tl.float8e4nv, bitcast=True).to(tl.float32) * k_scale[:, None]
        v = v.to(tl.float8e4nv, bitcast=True).to(tl.float32) * v_scale[:, None]
        tl.store(key_out + dest[:, None] + col[None, :], k, col[None, :] < dim)
        tl.store(value_out + dest[:, None] + col[None, :], v, col[None, :] < dim)

else:
    @triton.jit
    def _restore_fp8_pages(
        key_cache, value_cache, page_table, lengths, cu_query,
        key_out, value_out, table_out, lengths_out,
        table_batch_stride, table_page_stride, length_stride,
        table_width: tl.constexpr, input_pages: tl.constexpr,
        has_cu_query: tl.constexpr, max_query: tl.constexpr, window_left: tl.constexpr,
        output_pages_per_seq: tl.constexpr, page_size: tl.constexpr,
        heads: tl.constexpr, dim: tl.constexpr, packed_dim: tl.constexpr,
        rows_per_cta: tl.constexpr,
    ):
        out_page = tl.program_id(0)
        row_block = tl.program_id(1)
        seq = out_page // output_pages_per_seq
        seq_page = out_page % output_pages_per_seq
        length = tl.load(lengths + seq * length_stride)
        query_len = max_query
        if has_cu_query:
            query_len = tl.load(cu_query + seq + 1) - tl.load(cu_query + seq)
        first_page = 0
        if window_left >= 0:
            first_page = tl.maximum(length - query_len - window_left, 0) // page_size
        logical_page = first_page + seq_page
        page_start = logical_page * page_size
        valid = (logical_page < table_width) & (page_start < length)
        src_page = tl.load(
            page_table + seq * table_batch_stride + logical_page * table_page_stride,
            valid,
            0,
        ).to(tl.int64)

        if row_block == 0:
            tl.store(table_out + out_page, out_page)
            if seq_page == 0:
                tl.store(lengths_out + seq, length - first_page * page_size)

        row = row_block * rows_per_cta + tl.arange(0, rows_per_cta)
        col = tl.arange(0, 256)
        valid_row = (src_page > 0) & (src_page < input_pages)
        valid_row = valid_row & (page_start + row // heads < length)
        src = (src_page * page_size * heads + row) * packed_dim
        dest = (out_page * page_size * heads + row) * dim
        k_scale = tl.load(
            (key_cache + src + dim).to(tl.pointer_type(tl.float32)), valid_row, 0.0
        )
        v_scale = tl.load(
            (value_cache + src + dim).to(tl.pointer_type(tl.float32)), valid_row, 0.0
        )
        valid_elem = valid_row[:, None] & (col[None, :] < dim)
        k = tl.load(key_cache + src[:, None] + col[None, :], valid_elem, 0)
        v = tl.load(value_cache + src[:, None] + col[None, :], valid_elem, 0)
        k = k.to(tl.float8e4nv, bitcast=True).to(tl.float32) * k_scale[:, None]
        v = v.to(tl.float8e4nv, bitcast=True).to(tl.float32) * v_scale[:, None]
        tl.store(key_out + dest[:, None] + col[None, :], k, col[None, :] < dim)
        tl.store(value_out + dest[:, None] + col[None, :], v, col[None, :] < dim)

class Step5Fp8SwaKVPool(MHATokenToKVPool):
    """Store each K/V head as 192 E4M3 bytes followed by its FP32 scale.

    HiCache, page copies, and Mooncake can use the native MHA byte
    layout. The data and its scale travel and move as a single record.
    """

    def __init__(self, *, dtype, head_dim, **kwargs):
        if dtype != torch.bfloat16 or head_dim != _HEAD_DIM:
            raise ValueError("Step5 FP8 SWA requires BF16 activations and 192-wide heads")
        kwargs["allocation_label"] = "Step5 SWA FP8 E4M3"
        kwargs["kv_cache_layout"] = "nhd"
        super().__init__(dtype=torch.uint8, head_dim=FP8_HEAD_BYTES, **kwargs)

    def set_kv_buffer(
        self, layer, loc_info, cache_k, cache_v, k_scale=None, v_scale=None,
        layer_id_override=None, dcp_kv_mask=None,
    ):
        if dcp_kv_mask is not None:
            raise ValueError("Step5 FP8 SWA does not support DCP-masked writes")
        loc, _, _ = unwrap_write_loc(loc_info)
        if loc.numel() == 0:
            return
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        key = cache_k.reshape(-1, self.head_num, _HEAD_DIM).contiguous()
        value = cache_v.reshape(-1, self.head_num, _HEAD_DIM).contiguous()
        key_cache, value_cache = self.get_kv_buffer(layer_id)
        _store_fp8[(loc.numel(), self.head_num)](
            key, value, loc.contiguous(), key_cache, value_cache,
            key.stride(0), key.stride(1), value.stride(0), value.stride(1),
            key_cache.shape[0], self.head_num, _HEAD_DIM, FP8_HEAD_BYTES,
            num_warps=4,
        )

if _step5_role == "prefill":
    def restore_swa_window(
        key, value, page_table, lengths, cu_query, max_query, window_left, max_key
    ):
        input_pages, page_size, heads, _ = key.shape
        batch_size, table_width = page_table.shape
        if window_left >= 0:
            pages_needed = triton.cdiv(max_query + window_left + page_size - 1, page_size)
        else:
            pages_needed = table_width if max_key is None else triton.cdiv(max_key, page_size)
        pages_per_seq = max(1, min(table_width, pages_needed))
        pages = batch_size * pages_per_seq
        shape = (pages, page_size, heads, _HEAD_DIM)
        key_out = torch.empty(shape, dtype=torch.bfloat16, device=key.device)
        value_out = torch.empty_like(key_out)
        table_out = torch.empty((batch_size, pages_per_seq), dtype=torch.int32, device=key.device)
        lengths_out = torch.empty((batch_size,), dtype=torch.int32, device=key.device)
        rows_per_cta = 16
        _restore_fp8_pages[(pages_per_seq, page_size * heads // rows_per_cta, batch_size)](
            key, value, page_table, lengths, lengths if cu_query is None else cu_query,
            key_out, value_out, table_out, lengths_out,
            page_table.stride(0), page_table.stride(1), lengths.stride(0),
            table_width, input_pages, cu_query is not None, max_query, window_left,
            pages_per_seq, page_size, heads, _HEAD_DIM, FP8_HEAD_BYTES, rows_per_cta,
            num_warps=4,
        )
        return key_out, value_out, table_out, lengths_out
    def flash_attn_with_step5_fp8_swa(flash_attn, *, k_cache, v_cache, **kwargs):
        if k_cache.dtype == torch.uint8 and k_cache.shape[-1] == FP8_HEAD_BYTES:
            page_table = kwargs["page_table"]
            lengths = kwargs["cache_seqlens"]
            window_left = kwargs.get("window_size", (-1, -1))[0]
            window_left = -1 if window_left is None else window_left
            max_query = kwargs.get("max_seqlen_q")
            max_key = kwargs.get("max_seqlen_k")
            if max_query is None or not isinstance(lengths, torch.Tensor):
                raise ValueError("Step5 FP8 SWA requires paged attention with tensor lengths")
            k_cache, v_cache, page_table, lengths = restore_swa_window(
                k_cache, v_cache, page_table, lengths, kwargs.get("cu_seqlens_q"),
                max_query, window_left, max_key,
            )
            compact_max_key = page_table.shape[1] * k_cache.shape[1]
            kwargs.update(
                page_table=page_table,
                cache_seqlens=lengths,
                max_seqlen_k=compact_max_key if max_key is None else min(max_key, compact_max_key),
            )
        return flash_attn(k_cache=k_cache, v_cache=v_cache, **kwargs)

else:
    def restore_swa_window(
        key, value, page_table, lengths, cu_query, max_query, window_left, max_key
    ):
        input_pages, page_size, heads, _ = key.shape
        batch_size, table_width = page_table.shape
        if window_left >= 0:
            pages_needed = triton.cdiv(max_query + window_left + page_size - 1, page_size)
        else:
            pages_needed = table_width if max_key is None else triton.cdiv(max_key, page_size)
        pages_per_seq = max(1, min(table_width, pages_needed))
        pages = batch_size * pages_per_seq
        shape = (pages, page_size, heads, _HEAD_DIM)
        key_out = torch.empty(shape, dtype=torch.bfloat16, device=key.device)
        value_out = torch.empty_like(key_out)
        table_out = torch.empty((batch_size, pages_per_seq), dtype=torch.int32, device=key.device)
        lengths_out = torch.empty((batch_size,), dtype=torch.int32, device=key.device)
        rows_per_cta = 16
        _restore_fp8_pages[(pages, page_size * heads // rows_per_cta)](
            key, value, page_table, lengths, lengths if cu_query is None else cu_query,
            key_out, value_out, table_out, lengths_out,
            page_table.stride(0), page_table.stride(1), lengths.stride(0),
            table_width, input_pages, cu_query is not None, max_query, window_left,
            pages_per_seq, page_size, heads, _HEAD_DIM, FP8_HEAD_BYTES, rows_per_cta,
            num_warps=4,
        )
        return key_out, value_out, table_out, lengths_out
    @lru_cache(maxsize=8)
    def _log_direct_swa(rows):
        logging.getLogger(__name__).info("Step5 direct FP8 SWA active for %s query rows", rows)
    @lru_cache(maxsize=8)
    def _log_gate(rows):
        logging.getLogger(__name__).info("Step5 direct SWA gate combined for %s query rows", rows)
    def _try_direct_swa(key, value, page_table, lengths, max_query, window_left, kwargs):
        if os.environ.get("METAINFER_STEP5_ENABLE_SWA_FP8_DIRECT") != "1":
            return None
        query = kwargs.get("q")
        cu_query = kwargs.get("cu_seqlens_q")
        out = kwargs.get("out")
        head_gate = kwargs.get("head_gate")
        if (
            kwargs.get("ver") != 4
            or not kwargs.get("causal")
            or kwargs.get("window_size", (-1, -1))[1] != 0
            or kwargs.get("return_softmax_lse")
            or kwargs.get("attention_chunk") not in (None, 0)
            or kwargs.get("only_qv")
            or kwargs.get("softcap") not in (None, 0, 0.0)
            or any(kwargs.get(name) is not None for name in (
                "k", "v", "qv", "rotary_cos", "rotary_sin", "rotary_seqlens",
                "cache_batch_idx", "cache_leftpad", "score_mod", "mask_mod",
                "rel_bias", "sinks", "q_descale", "k_descale", "v_descale",
                "sfq", "sfk", "sfv",
            ))
            or window_left not in (511, 512)
            or not 1 <= max_query <= 8
            or key.shape[-3:] != (64, 1, FP8_HEAD_BYTES)
            or value.shape != key.shape
            or value.dtype != torch.uint8
            or not key.is_contiguous()
            or not value.is_contiguous()
            or query is None
            or query.dtype != torch.bfloat16
            or query.shape != (lengths.numel() * max_query, 8, _HEAD_DIM)
            or not query.is_contiguous()
            or cu_query is None
            or not cu_query.is_contiguous()
            or not lengths.is_contiguous()
            or cu_query.numel() != lengths.numel() + 1
            or cu_query.dtype != torch.int32
            or lengths.dtype != torch.int32
            or page_table.dtype != torch.int32
            or page_table.stride(1) != 1
            or (out is not None and (
                out.shape != query.shape or out.dtype != query.dtype or not out.is_contiguous()
            ))
            or (head_gate is not None and (
                head_gate.dtype != torch.bfloat16 or head_gate.numel() != query.shape[0] * query.shape[1]
                or not head_gate.is_contiguous()
            ))
        ):
            return None

        from sglang.kernels.ops.attention.step5.small_swa_verify import small_swa

        _log_direct_swa(max_query)
        if head_gate is not None:
            _log_gate(max_query)
        return small_swa(
            query, key, value, page_table, lengths, cu_query, window_left,
            kwargs["softmax_scale"], head_gate=head_gate, out=out, rows=max_query,
            block_n=32 if lengths.numel() <= 4 else 64,
        )
    def flash_attn_with_step5_fp8_swa(flash_attn, *, k_cache, v_cache, **kwargs):
        if k_cache.dtype == torch.uint8 and k_cache.shape[-1] == FP8_HEAD_BYTES:
            page_table = kwargs["page_table"]
            lengths = kwargs["cache_seqlens"]
            window_left = kwargs.get("window_size", (-1, -1))[0]
            window_left = -1 if window_left is None else window_left
            max_query = kwargs.get("max_seqlen_q")
            max_key = kwargs.get("max_seqlen_k")
            if max_query is None or not isinstance(lengths, torch.Tensor):
                raise ValueError("Step5 FP8 SWA requires paged attention with tensor lengths")
            direct = _try_direct_swa(
                k_cache, v_cache, page_table, lengths, max_query, window_left, kwargs,
            )
            if direct is not None:
                return direct
            k_cache, v_cache, page_table, lengths = restore_swa_window(
                k_cache, v_cache, page_table, lengths, kwargs.get("cu_seqlens_q"),
                max_query, window_left, max_key,
            )
            compact_max_key = page_table.shape[1] * k_cache.shape[1]
            kwargs.update(
                page_table=page_table,
                cache_seqlens=lengths,
                max_seqlen_k=compact_max_key if max_key is None else min(max_key, compact_max_key),
            )
        gate = kwargs.pop("head_gate", None)
        result = flash_attn(k_cache=k_cache, v_cache=v_cache, **kwargs)
        if gate is not None:
            from sglang.srt.step5_gate import fused_sigmoid_mul
            flat = fused_sigmoid_mul(result.reshape(-1, 8 * 192),
                gate.unsqueeze(-1).expand(-1,-1,192), round_gate=True)
            result = flat.view_as(result)
        return result
