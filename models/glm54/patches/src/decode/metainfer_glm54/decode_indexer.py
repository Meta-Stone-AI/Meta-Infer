"""SM120 target verification. Keep full TopK, compact page tables and EAGLE order."""

import torch


def score(q, kv, w, ctx, table, sms, mode, rank, fn, plan):
    """Return logits and their original interval. No host reads or KV approximation."""
    t = q.shape[0]
    split = mode in ("split", "both")
    grouped = mode in ("pair", "both")
    n = 2 if grouped else 1
    if split:
        # Slice requests, not individual draft tokens; padding needs no special handling.
        step = 2 * ((t // 2 + 3) // 4)
        start = rank * step
        stop = min(t, start + step)
    else:
        start, stop = 0, t
    assert stop > start and (stop - start) % n == 0
    context = ctx[start:stop].reshape(-1, n).contiguous()
    schedule = plan(context, 64, sms)
    # The verify metadata kernel writes both rows from req_to_token for the
    # same request to its full length. Select the longer row for page boundaries.
    pages = table[start + n - 1 : stop : n]
    logits = fn(
        q[start:stop].view(-1, n, 32, 128),
        kv,
        w[start:stop],
        context,
        pages,
        schedule,
        table.shape[1] * 64,
        clean_logits=False,
    )
    return logits, start, stop


def collect(part, t, ag):
    stride = 2 * ((t // 2 + 3) // 4)
    if part.shape[0] < stride:
        padded = part.new_full((stride, 2048), -1)
        padded[: part.shape[0]].copy_(part)
        part = padded
    full = part.new_empty((4 * stride, 2048))
    ag(full.view(torch.float32), part.view(torch.float32))
    return full[:t]


def eligible(mode, minrows, t, b, q, w, ctx, table, meta, platform):
    return (
        mode in ("split", "pair", "both")
        and platform.is_sm120
        and 20 <= t <= 64
        and t >= minrows
        and b * 2 == t
        and q.shape == (t, 32, 128)
        and q.is_contiguous()
        and q.dtype == torch.float8_e4m3fn
        and w.shape == (t, 32)
        and w.is_contiguous()
        and w.dtype == torch.float32
        and ctx.shape == (t, 1)
        and ctx.is_contiguous()
        and ctx.dtype == torch.int32
        and table.shape[0] == t
        and table.stride(1) == 1
        and table.dtype == torch.int32
        and meta.attn_metadata.real_page_table is table
        and meta.attn_metadata.page_size == 64
        and meta.get_seqlens_expanded().shape == (t,)
        and meta.dcp_size == 4
        and not meta.force_unfused_topk
        and meta.topk_backend.should_use_topk_v2()
    )


# Transfer positions, not physical slots. A DCP rank can have its own page map.
import triton
import triton.language as tl


@triton.jit
def _map_pages(X, Table, Lens, Y, RS: tl.constexpr):
    r = tl.program_id(0)
    i = tl.program_id(1) * 512 + tl.arange(0, 512)
    ix = r * 2048 + i
    raw = tl.load(X + ix)
    valid = (raw >= 0) & (raw < tl.load(Lens + r))
    page = tl.load(Table + r * RS + (raw >> 6), mask=valid, other=0)
    tl.store(Y + ix, tl.where(valid, (page << 6) + (raw & 63), -1))


def local_slots(x, table, lengths):
    assert table.stride(1) == 1 and lengths.is_contiguous()
    out = torch.empty_like(x)
    _map_pages[(x.shape[0], 4)](x, table, lengths, out, table.stride(0), num_warps=4)
    return out


_glm54_widths = set()


def split_select(scores, lengths, table, start, stop, ag):
    from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2, topk_transform_paged_v2

    part = scores.new_empty((stop - start, 2048), dtype=torch.int32)
    lens = lengths[start:stop]
    # The verification graph carries padded physical KV pages past the logical
    # context limit. The top-k tie breaker packs only 20 index bits in mode 2.
    # Match SGLang mode 1 on wide tables. Never discard a page or clamp a length.
    ordered = scores.shape[1] <= (1 << 20)
    marker = (scores.shape[1], ordered)
    if marker not in _glm54_widths:
        print("GLM54 IDX width", scores.shape[1], "ordered", ordered, flush=True)
        _glm54_widths.add(marker)
    topk_transform_paged_v2(scores, lens, None, part, 64, plan_topk_v2(lens), deterministic=ordered)
    if ag is None:  # single-rank microbenchmark
        return local_slots(part, table[start:stop], lens)
    raw = collect(part, table.shape[0], ag)
    return local_slots(raw, table, lengths)
