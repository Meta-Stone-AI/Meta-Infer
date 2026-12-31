import torch, triton
import triton.language as tl


@triton.jit
def _bounded_logits(
    q_ptr,  # [R, H, 128] fp8
    w_ptr,  # [R, H] fp32
    pages_ptr,  # [B, NP] int32
    row_batch_ptr,  # [R] int64
    pos_ptr,  # [R] int64 query positions; groups before the query's are scored
    buf_ptr,
    buf_page_stride,
    out_ptr,  # [R, G] fp32
    pages_stride,
    num_pages,
    G,
    H: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    FILL: tl.constexpr,
):
    r = tl.program_id(0)
    gb = tl.program_id(1)
    pos = tl.load(pos_ptr + r)
    upper = tl.minimum(tl.maximum(pos // RATIO, 0), G)
    last = tl.cdiv(upper, BLOCK_G)
    # Process real score tiles only. Each CTA also initializes a contiguous
    # disjoint section after the last partial tile. No CPU sequence-length read.
    tail = last * BLOCK_G + gb * FILL
    if tail < G:
        j = tail + tl.arange(0, FILL)
        tl.store(out_ptr + r * G + j, -float("inf"), j < G)
    for block in tl.range(gb, last, tl.num_programs(1), num_stages=1):
        groups = block * BLOCK_G + tl.arange(0, BLOCK_G)
        in_range = groups < G
        live = groups < upper
        b = tl.load(row_batch_ptr + r)
        tok = groups * RATIO
        page_col = tl.minimum(tok // 64, num_pages - 1)
        page = tl.load(pages_ptr + b * pages_stride + page_col, mask=live, other=0).to(tl.int64)
        slot = page * 64 + tok % 64
        kpage = slot // PAGE
        krow = slot % PAGE
        d = tl.arange(0, 128)
        kbase = buf_ptr + kpage * buf_page_stride
        k = tl.load(
            kbase[:, None] + krow[:, None] * 128 + d[None, :],
            mask=live[:, None],
            other=0,
        ).to(tl.float8e4nv, bitcast=True)
        ks = tl.load(
            (kbase + PAGE * 128 + krow * 4).to(tl.pointer_type(tl.float32)),
            mask=live,
            other=0.0,
        )
        hs = tl.arange(0, H)
        q = tl.load(q_ptr + (r * H + hs[:, None]) * 128 + d[None, :])
        w = tl.load(w_ptr + r * H + hs)
        s = tl.dot(q, tl.trans(k), max_num_imprecise_acc=0)  # [H, BLOCK_G] fp32
        s = tl.maximum(s, 0.0) * w[:, None]
        logits = tl.sum(s, axis=0) * ks
        logits = tl.where(live, logits, -float("inf"))
        tl.store(out_ptr + r * G + groups, logits, mask=in_range)


def bounded(q, w, pages, batch, pos, buf, page, g, fill=512):
    r, h, _ = q.shape
    out = q.new_empty((r, g), dtype=torch.float32)
    _bounded_logits[(r, triton.cdiv(g, fill))](
        q,
        w,
        pages,
        batch,
        pos,
        buf,
        buf.stride(0),
        out,
        pages.stride(0),
        pages.size(1),
        g,
        h,
        4,
        page,
        64,
        fill,
        num_warps=4,
    )
    return out
