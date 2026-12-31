"""Opt-in GLM53 prefill preparation; no shared mutable GPU workspace."""
import logging
import os
from typing import NamedTuple
import torch

def _read_bool(name):
    value = os.environ.get(name, "0").lower()
    if value not in ("0", "1", "false", "true"):
        raise ValueError(f"{name} must be 0 or 1")
    return value in ("1", "true")

QPREP_DIRECT = _read_bool("METAINFER_GLM53_ENABLE_DIRECT_QUERY_PREPARATION")
INDEXER_WAVE_ROWS = _read_bool("METAINFER_GLM53_ENABLE_INDEXER_WAVE_ROW_LIMIT")
INDEXER_CHUNK_ROWS = int(os.environ.get("METAINFER_GLM53_INDEXER_CHUNK_ROWS", "0"))
if INDEXER_CHUNK_ROWS not in (0, 128, 256, 512, 1024, 2048):
    raise ValueError("METAINFER_GLM53_INDEXER_CHUNK_ROWS must be 0/128/256/512/1024/2048")

_OWNER = object()
_REUSE_LOGGED = False
logger = logging.getLogger(__name__)

def indexer_chunk_rows(budget_rows, *, eligible):
    """Only shrink an already-required logits chunk; never enlarge the budget."""
    if eligible and INDEXER_CHUNK_ROWS:
        return min(budget_rows, INDEXER_CHUNK_ROWS)
    return budget_rows

def indexer_wave_rows(budget_rows, num_cols, *, eligible, num_sms):
    """Bound SM120 H32/D128 MQA rows to one full BLOCK_Q=4 SM wave.

    The caller qualifies model, hardware, CP/eager mode and subtracts the
    SM held by a concurrent PP recv. This only shrinks the allocation limit.
    Short contexts retain the original launch shape.
    """
    if INDEXER_WAVE_ROWS and eligible and num_cols >= 32768 and num_sms > 0:
        return min(budget_rows, 4 * num_sms)
    return budget_rows

def make_direct_q(q_nope, weight, *, eligible):
    """BF16 absorbed BMM into a fresh final-layout buffer, or None for fallback."""
    if not QPREP_DIRECT or not eligible or not q_nope.is_cuda:
        return None
    if (q_nope.ndim != 3 or q_nope.shape[0] < 2048
            or tuple(q_nope.shape[1:]) != (64, 192)
            or tuple(weight.shape) != (64, 192, 512)
            or q_nope.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or weight.device != q_nope.device
            or q_nope.requires_grad or weight.requires_grad
            or torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()
            or torch.cuda.get_device_capability(q_nope.device) != (12, 0)):
        return None
    packed = q_nope.new_empty((q_nope.shape[0], 64, 576))
    torch.bmm(q_nope.transpose(0, 1), weight,
              out=packed[..., :512].transpose(0, 1))
    return packed

def finish_direct_q(packed, q_rope):
    """Copy post-RoPE values; retain root ownership even under inference_mode."""
    packed[..., 512:].copy_(q_rope)
    q_nope, rope = packed[..., :512], packed[..., 512:]
    # A tensor view's _base is absent in inference_mode. Keep an explicit root
    # reference on the producer output; root does not refer back to the view.
    q_nope._glm53_packed_q = (_OWNER, packed)
    return q_nope, rope

def view_direct_q(q, num_heads, head_dim):
    """Preserve our already-shaped output through the eager backend reshape."""
    marker = getattr(q, "_glm53_packed_q", None)
    if (QPREP_DIRECT and q.ndim == 3
            and tuple(q.shape[1:]) == (num_heads, head_dim)
            and isinstance(marker, tuple) and len(marker) == 2
            and marker[0] is _OWNER):
        return q
    return q.view(-1, num_heads, head_dim)

def reuse_direct_q(q_nope, q_rope):
    """Return only our exact owned layout. Independent views/copies fall back."""
    marker = getattr(q_nope, "_glm53_packed_q", None)
    if not isinstance(marker, tuple) or len(marker) != 2 or marker[0] is not _OWNER:
        return None
    packed = marker[1]
    n = packed.shape[0]
    if (tuple(packed.shape) != (n, 64, 576) or not packed.is_contiguous()
            or tuple(q_nope.shape) != (n, 64, 512)
            or tuple(q_rope.shape) != (n, 64, 64)
            or q_nope.dtype != packed.dtype or q_rope.dtype != packed.dtype
            or q_nope.device != packed.device or q_rope.device != packed.device
            or q_nope.stride() != packed.stride() or q_rope.stride() != packed.stride()
            or q_nope.data_ptr() != packed.data_ptr()
            or q_rope.data_ptr() != packed.data_ptr() + 512 * packed.element_size()):
        return None
    global _REUSE_LOGGED
    if not _REUSE_LOGGED:
        logger.info("GLM53 direct Q consumed without concat")
        _REUSE_LOGGED = True
    return packed

TOPK_PAGE_VIEW = _read_bool("METAINFER_GLM53_ENABLE_TOPK_PAGE_VIEW")
TOPK_UNIT_METADATA = _read_bool("METAINFER_GLM53_ENABLE_TOPK_UNIT_METADATA")
INDEXER_BATCH_PLAN = _read_bool("METAINFER_GLM53_ENABLE_INDEXER_BATCH_PLAN")
_PAGE_VIEW_LOGGED = False
_BATCH_PLAN_LOGGED = False


def singleton_page_table_view(table, indices, *, eligible, plan=None):
    """Read-only CP row broadcast; keep the original TopK CUDA kernel.

    FlashInfer's row-to-batch mapping avoids materializing repeated page rows.
    The existing SGL kernel already accepts stride(0)=0, so the singleton case
    needs only a view. An asynchronous assertion preserves invalid-map failure.
    """
    if (not TOPK_PAGE_VIEW or not eligible or not isinstance(indices, torch.Tensor)
            or table.ndim != 2 or table.shape[0] != 1
            or table.shape[1] < 32768 or table.stride(1) != 1
            or table.dtype != torch.int32 or indices.ndim != 1
            or indices.shape[0] < 128
            or indices.dtype not in (torch.int32, torch.int64)
            or indices.device != table.device):
        return None
    if not _plan_owns_map_view(plan, table, indices):
        torch._assert_async((indices == 0).all(), "singleton page table requires row-zero mapping")
    global _PAGE_VIEW_LOGGED
    if not _PAGE_VIEW_LOGGED:
        logger.info("GLM53_TOPK_PAGE_VIEW engaged: singleton read-only stride-zero table")
        _PAGE_VIEW_LOGGED = True
    return table.expand(indices.shape[0], -1)


class IndexerBatchPlan(NamedTuple):
    """Owned by one eager forward's DSAMetadata; inputs are read-only in forward."""
    seq_len_sum: int
    max_seq_len: int
    unit_query_lens: torch.Tensor
    table: torch.Tensor
    token_to_batch: torch.Tensor


def make_indexer_batch_plan(seq_lens_cpu, token_to_batch, table, *, eligible):
    """Hoist singleton metadata work out of the layer loop, or fall back.

    The caller builds this after CP/kpool metadata preparation, excludes graphs,
    and keeps it on that forward's metadata object. No tensor is retained globally.
    """
    if not INDEXER_BATCH_PLAN or not eligible:
        return None
    if (not isinstance(seq_lens_cpu, torch.Tensor)
            or seq_lens_cpu.device.type != "cpu"
            or seq_lens_cpu.ndim != 1 or seq_lens_cpu.numel() != 1
            or seq_lens_cpu.dtype not in (torch.int32, torch.int64)
            or not isinstance(token_to_batch, torch.Tensor)
            or token_to_batch.ndim != 1 or token_to_batch.numel() < 128
            or token_to_batch.stride(0) != 1
            or token_to_batch.dtype not in (torch.int32, torch.int64)
            or not isinstance(table, torch.Tensor)
            or table.ndim != 2 or table.shape[0] != 1
            or table.shape[1] < 32768 or table.stride(1) != 1
            or table.dtype != torch.int32 or table.device != token_to_batch.device):
        return None
    seq_len = int(seq_lens_cpu[0].item())
    if seq_len < 0:
        return None
    torch._assert_async(
        (token_to_batch == 0).all(), "singleton page table requires row-zero mapping"
    )
    global _BATCH_PLAN_LOGGED
    if not _BATCH_PLAN_LOGGED:
        logger.info("GLM53_INDEXER_BATCH_PLAN engaged: batch-owned singleton metadata")
        _BATCH_PLAN_LOGGED = True
    return IndexerBatchPlan(
        seq_len, seq_len,
        torch.ones(token_to_batch.numel(), dtype=torch.int32, device=table.device),
        table, token_to_batch,
    )


def _plan_owns_map_view(plan, table, indices):
    if (not isinstance(plan, IndexerBatchPlan) or plan.table is not table
            or indices.stride(0) != 1
            or indices.dtype != plan.token_to_batch.dtype
            or indices.device != plan.token_to_batch.device):
        return False
    # Explicit ownership works under inference_mode, where tensor._base is absent.
    # Only contiguous subranges of the once-validated map may skip revalidation.
    offset = indices.data_ptr() - plan.token_to_batch.data_ptr()
    itemsize = indices.element_size()
    return (offset >= 0 and offset % itemsize == 0
            and offset // itemsize + indices.numel() <= plan.token_to_batch.numel())
