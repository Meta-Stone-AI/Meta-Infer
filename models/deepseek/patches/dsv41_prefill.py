"""Dense Prefill indexer. Use the exact original 64-byte FP4 rows and four-byte scales."""

import os
import logging
from pathlib import Path
from sglang.srt import dsv41_schedule
import json
import torch
import triton
import triton.language as tl

READ = int(os.getenv("METAINFER_DSV41_PREFILL_READ", "0"))
QUERY = os.getenv("METAINFER_DSV41_PREFILL_QUERY") == "1"
assert READ in (0, 1, 2)
ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
LOG = logging.getLogger(__name__)
SEEN = set()


@triton.jit
def _read_pages(
    R2T,
    REQ,
    BUF,
    DEST,
    SF,
    SLOTS,
    b,
    start,
    length,
    req_stride: tl.constexpr,
    buf_stride: tl.constexpr,
    capacity: tl.constexpr,
    RATIO: tl.constexpr,
    B: tl.constexpr,
):
    j = tl.program_id(0) * B + tl.arange(0, B)
    valid = j < length
    req = tl.load(REQ + b).to(tl.int64)
    tok = tl.load(R2T + req * req_stride + j * RATIO, mask=valid, other=0).to(tl.int64)
    slot = tok // RATIO
    off = start + j
    tl.store(SLOTS + off, slot, mask=valid)
    loc = tl.where(slot < 0, slot + capacity, slot)
    valid = valid & (loc >= 0) & (loc < capacity)
    page = (loc // 64) * buf_stride
    row = loc % 64
    w = tl.arange(0, 16)
    v = tl.load(BUF + (page + row * 16)[:, None] + w[None, :], mask=valid[:, None], other=0)
    scale = tl.load(BUF + page + 1024 + row, mask=valid, other=0)
    tl.store(DEST + off[:, None] * 16 + w[None, :], v, mask=j[:, None] < length)
    tl.store(SF + off, scale, mask=j < length)


def read_pages(r2t, req, buf, lc, ratio):
    n = sum(lc)
    slots = torch.empty((n,), dtype=torch.int64, device=r2t.device)
    payload = buf.new_empty((n, 64), dtype=torch.int8)
    sf = buf.new_empty((n,), dtype=torch.int32)
    p32 = payload.view(torch.int32)
    b32 = buf.view(torch.int32)
    base = 0
    for i, length in enumerate(lc):
        if length:
            _read_pages[(triton.cdiv(length, 64),)](
                r2t,
                req,
                b32,
                p32,
                sf,
                slots,
                i,
                base,
                length,
                r2t.stride(0),
                b32.stride(0),
                buf.shape[0] * 64,
                ratio,
                64,
                num_warps=4,
            )
        base += length
    return slots, payload, sf


def reference(owner, layer, req, lc):
    js = []
    for r, length in enumerate(lc):
        if length:
            j = torch.arange(length, device=req.device)
            js.append(
                owner.req_to_token[req[r], j * layer.compress_ratio].to(torch.int64) // layer.compress_ratio
            )
    slots = torch.cat(js)
    return slots, *owner.token_to_kv_pool.get_low_ratio_index_k_fp4(layer.layer_id, slots)


def verify(layer, domain, got, ref):
    from sglang.srt.runtime_context import get_parallel

    ok = [torch.equal(x, y) for x, y in zip(got, ref, strict=True)]
    rank = get_parallel().attn_cp_rank
    with (ROOT / f"pack-rank{rank}.jsonl").open("a") as f:
        print(json.dumps(dict(layer=layer.layer_id, site=domain, rows=got[0].shape[0], match=ok)), file=f)
    if not all(ok):
        raise RuntimeError(f"Prefill {domain} mismatch on layer {layer.layer_id}: {ok}")


def keys(owner, layer, fb, req, lc):
    if not READ or not fb.forward_mode.is_extend_without_speculative():
        return reference(owner, layer, req, lc)
    r2t = owner.req_to_token
    pool = owner.token_to_kv_pool
    r = layer.compress_ratio
    buf = pool.get_index_k_with_scale_buffer(layer.layer_id)
    if not (
        r in (1, 2)
        and pool.get_index_k_page_size(r) == 64
        and buf.is_cuda
        and buf.ndim == 2
        and buf.dtype in (torch.uint8, torch.int8)
        and buf.stride(1) == 1
        and buf.shape[1] == 64 * 68
        and buf.stride(0) % 4 == 0
        and r2t.stride(1) == 1
        and req.ndim == 1
        and req.stride(0) == 1
    ):
        return reference(owner, layer, req, lc)
    tail = owner.tail_forward_metadata
    cache = getattr(owner, "_dsv41_prefill_keys", None)
    if layer.layer_id == 20:
        owner._dsv41_prefill_keys = cache = None
    # This reference is valid for just one original forward. Only layers
    # consuming this very same K storage may share its dense copy.
    use = (
        READ == 2
        and r == 1
        and tail is not None
        and cache is not None
        and layer.layer_id in (24, 28, 32, 36)
        and cache[0] is tail
        and owner.forward_metadata is tail
        and cache[1] is fb
        and cache[2] == tuple(lc)
        and cache[3] == buf.data_ptr()
    )
    answer = cache[4] if use else read_pages(r2t, req, buf, lc, r)
    if READ == 2 and layer.layer_id == 20 and tail is not None:
        owner._dsv41_prefill_keys = (tail, fb, tuple(lc), buf.data_ptr(), answer)
    elif layer.layer_id == 36:
        owner._dsv41_prefill_keys = None
    site = "reuse" if use else "read"
    if (site, layer.layer_id) not in SEEN:
        LOG.info("METAINFER_DSV41_PREFILL %s layer=%s lc=%s", site, layer.layer_id, lc)
        SEEN.add((site, layer.layer_id))
    if dsv41_schedule.diagnostic(ROOT / "prefill-check"):
        verify(layer, site, answer, reference(owner, layer, req, lc))
    return answer


def query(layer, x, q_lora, pos, quantize):
    idx = layer.indexer

    def ref():
        q = idx.queries(q_lora, layer.freqs_cis[pos])
        heads = q.size(1)
        v, s = quantize(q.flatten(0, 1), rne=True)
        return v.view(len(q), heads, 64), s.view(len(q), heads), idx.head_weights(x).float()

    if not (
        QUERY
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and idx.index_head_dim == 128
        and pos.is_contiguous()
    ):
        return ref()
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import index_q_rope_pack_weights

    q, _ = idx.wq_b(q_lora)
    m = q.shape[0]
    h = idx.n_local_heads
    v, s, w = index_q_rope_pack_weights(
        q.view(m, h, 128),
        torch.view_as_real(layer.freqs_cis).flatten(-2),
        pos,
        idx.head_weights_raw(x),
        idx.head_weight_scale,
    )
    result = v.view(m, h, 64), s.view(m, h), w
    if ("query", layer.layer_id) not in SEEN:
        LOG.info("METAINFER_DSV41_PREFILL query layer=%s m=%s", layer.layer_id, m)
        SEEN.add(("query", layer.layer_id))
    if dsv41_schedule.diagnostic(ROOT / "prefill-check"):
        verify(layer, "query", result, ref())
    return result
