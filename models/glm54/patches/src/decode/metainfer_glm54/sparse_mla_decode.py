import torch, triton, triton.language as tl


@triton.jit
def _packed(
    q_ptr,
    kv_ptr,
    scale_ptr,
    rope_ptr,
    idx_ptr,
    len_ptr,
    ck,
    cs,
    cr,
    ci,
    cl,
    o_ptr,
    lse_ptr,
    sm_scale,
    topk,
    SPLITS: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    D_QK: tl.constexpr,
    D_V: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IDX64: tl.constexpr,
    RETURN_LSE: tl.constexpr,
    DUAL: tl.constexpr,
):
    t = tl.program_id(0)
    # Token offsets in int64: at h=128 the q offset t*H*D_QK passes 2^31 from
    # t=29128 and the output offset from t=32768, wrapping to another token.
    t64 = t.to(tl.int64)
    D_TAIL: tl.constexpr = D_QK - D_V

    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    hmask = h < H
    dv = tl.arange(0, D_V)
    dt = tl.arange(0, D_TAIL)

    qb = q_ptr + t64 * H * D_QK
    q_main = tl.load(qb + h[:, None] * D_QK + dv[None, :], mask=hmask[:, None], other=0.0)
    q_tail = tl.load(qb + h[:, None] * D_QK + (D_V + dt)[None, :], mask=hmask[:, None], other=0.0)

    m_i = tl.full([BLOCK_H], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([BLOCK_H, D_V], tl.float32)

    n = tl.arange(0, BLOCK_N)
    sid = tl.program_id(2)
    dst = t64 * (SPLITS + DUAL) + sid
    start = sid * BLOCK_N
    step = BLOCK_N * SPLITS
    k_len = tl.load(len_ptr + t).to(tl.int32)
    idx = idx_ptr + t64 * topk
    if DUAL:
        # A single extra CTA per query/head tile executes just the local SWA.
        # Select pointers outside the loop. No mixing between different banks.
        if sid == SPLITS:
            start = 0
            step = BLOCK_N
            kv_ptr = ck
            scale_ptr = cs
            rope_ptr = cr
            idx = ci + t64 * 128
            k_len = tl.load(cl + t).to(tl.int32)
    for k0 in tl.range(start, k_len, step):
        slot = tl.load(idx + k0 + n, mask=(k0 + n) < k_len, other=-1)
        valid = slot > 0
        if IDX64:
            row = tl.where(valid, slot, 0).to(tl.int64)
        else:
            row = tl.where(valid, slot, 0)
        b = tl.load(kv_ptr + row[:, None] * 416 + tl.arange(0, 256)[None, :], mask=valid[:, None], other=0)
        bits = tl.inline_asm_elementwise(
            asm="{ .reg .b8 f; cvt.u8.u32 f, $1; cvt.rn.f16x2.e2m1x2 $0, f; }",
            constraints="=r,r",
            args=[b.to(tl.uint32)],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        lo = (bits & 65535).to(tl.uint16).to(tl.float16, bitcast=True)
        hi = (bits >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
        x3 = tl.join(lo, hi).reshape((BLOCK_N, 32, 16)).to(tl.float32)
        sf = tl.load(
            scale_ptr + row[:, None] * 416 + tl.arange(0, 32)[None, :], mask=valid[:, None], other=0.0
        )
        kv_main = (x3 * (sf.to(tl.float32) * 0.0625)[:, :, None]).reshape((BLOCK_N, 512)).to(tl.bfloat16)
        kv_tail = tl.load(rope_ptr + row[:, None] * 208 + dt[None, :], mask=valid[:, None], other=0.0)
        qk = tl.dot(q_main, tl.trans(kv_main))
        qk = tl.dot(q_tail, tl.trans(kv_tail), qk) * sm_scale
        qk = tl.where(valid[None, :], qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(kv_main.dtype), kv_main)
        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc * (1.0 / l_safe[:, None])
    tl.store(
        o_ptr + dst * H * D_V + h[:, None] * D_V + dv[None, :],
        acc.to(o_ptr.dtype.element_ty),
        mask=hmask[:, None],
    )
    if RETURN_LSE:
        # Natural-log softmax normalizer for GLM Loop's two-bank merge.
        tl.store(lse_ptr + dst * H + h, m_i + tl.log(l_safe), mask=hmask)


from triton.language.extra import libdevice


@triton.jit
def _finish(
    O, L, Y, M, Valid, H: tl.constexpr, R: tl.constexpr, S: tl.constexpr, DUAL: tl.constexpr, B: tl.constexpr
):
    # Prefix splits in planes [0,S), optional current window in plane S.
    # Match the original split layout and BF16 rounding between reductions.
    t = tl.program_id(0)
    h = tl.program_id(1) * B + tl.arange(0, B)
    p = tl.arange(0, S)
    row = (t * (S + DUAL) + p[:, None]) * H + h[None, :]
    l = tl.load(L + row)
    m = tl.max(l, 0)
    mx = tl.where(m == -float("inf"), 0.0, m)
    w = tl.exp(l - mx[None, :])
    z = tl.sum(w, 0)
    z = tl.where(z == 0.0, 1.0, z)
    d = tl.arange(0, 512)
    a = tl.load(O + row[:, :, None] * 512 + d[None, None, :]).to(tl.float32)
    y = tl.sum(a * w[:, :, None], 0) / z[:, None]
    stat = m + tl.log(z)
    if DUAL:
        bidx = (t * (S + 1) + S) * H + h
        other = tl.load(L + bidx)
        b = tl.load(O + bidx[:, None] * 512 + d[None, :]).to(tl.float32)
        empty_a = tl.abs(stat) == float("inf")
        empty_b = tl.abs(other) == float("inf")
        a_l = tl.where(empty_a, -float("inf"), stat)
        b_l = tl.where(empty_b, -float("inf"), other)
        live = (tl.load(Valid + t) != 0) & (~(empty_a & empty_b))
        peak = tl.where(live, tl.maximum(a_l, b_l), 0.0)
        wa = libdevice.exp(a_l - peak)
        wb = libdevice.exp(b_l - peak)
        denom = tl.where(live, wa + wb, 1.0)
        sa = tl.math.div_rn(wa, denom)
        sb = tl.math.div_rn(wb, denom)
        av = tl.where(empty_a[:, None], 0.0, y.to(tl.bfloat16).to(tl.float32))
        bv = tl.where(empty_b[:, None], 0.0, b)
        y = tl.where(live[:, None], tl.fma(av, sa[:, None], bv * sb[:, None]), 0.0)
        stat = tl.where(live, peak + libdevice.log(denom), -float("inf"))
    tl.store(Y + (t * R + h[:, None]) * 512 + d[None, :], y)
    tl.store(M + t * R + h, stat * 1.4426950408889634)


@triton.jit
def _localize(Slots, Len, Out, Counts, RS: tl.constexpr, LS: tl.constexpr, Rank: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 2048)
    valid = tl.load(Len + row * LS) > 0
    x = tl.load(Slots + row * RS + col)
    # Preserve original treatment of 0. Direct attention rejects slot 0.
    owned = (x >= 0) & ((x & 3) == Rank) & valid
    off = tl.cumsum(owned.to(tl.int32), axis=0) - 1
    count = tl.sum(owned.to(tl.int32), axis=0)
    tl.store(Out + row * 2048 + off, x >> 2, mask=owned)
    # All reads are bounded by Counts. Also initialize tail for fallback readers.
    tl.store(Out + row * 2048 + count + col, -1, mask=col < 2048 - count)
    tl.store(Counts + row, count)


def localize(cache, metadata, layer_id, topk_indices, slots, lengths, rank):
    if not (
        topk_indices is not None
        and cache.metadata is metadata
        and cache.layer_id == layer_id - 1
        and cache.topk_indices is topk_indices
    ):
        t = slots.shape[0]
        assert slots.shape == (t, 2048) and slots.stride(1) == 1 and lengths.shape == (t,)
        result = torch.empty((t, 2048), device=slots.device, dtype=slots.dtype)
        counts = torch.empty((t,), device=slots.device, dtype=torch.int32)
        _localize[(t,)](slots, lengths, result, counts, slots.stride(0), lengths.stride(0), rank, num_warps=4)
        cache.metadata = metadata
        cache.topk_indices = topk_indices
        cache.page_table, cache.counts = result, counts
        cache.csr_indptr = cache.csr_indices = None
    cache.layer_id = layer_id
    return cache.page_table, cache.counts


def run(q, kv, ids, lens, scale, window=None, heads=32, config=None, stats=None):
    t, h, d = q.shape
    dual = window is not None
    assert q.dtype == torch.bfloat16 and (h, d) == (32, 576)
    assert kv.dtype == torch.uint8 and kv.is_contiguous() and kv.shape[-1] == 416
    assert ids.shape == (t, 2048) and lens.shape == (t,) and heads in (8, 16, 32)
    cfg = config or ((16, 32, 4, 2, 8) if t <= 12 else (32, 32, 4, 1, 8 if t <= 24 else 4 if t <= 48 else 2))
    bh, bn, w, st, s = cfg
    q, kv = q.contiguous(), kv.view(-1, 416)
    if dual:
        cur, ci, cl, valid = window
        assert cur.dtype == kv.dtype and cur.is_contiguous() and cur.shape[-1] == 416
        assert ci.shape == (t, 128) and cl.shape == (t,) and valid.numel() == t
        cur, valid = cur.view(-1, 416), valid.reshape(-1).contiguous()
    else:
        cur, ci, cl, valid = kv, ids, lens, None
    o = torch.empty((t * (s + int(dual)), h, 512), device=q.device, dtype=q.dtype)
    l = torch.empty((t * (s + int(dual)), h), device=q.device, dtype=torch.float32)
    kernel = _packed[(t, triton.cdiv(h, bh), s + int(dual))](
        q,
        kv,
        kv[:, 256:288].view(torch.float8_e4m3fn),
        kv[:, 288:].view(torch.bfloat16),
        ids.contiguous(),
        lens.contiguous(),
        cur,
        cur[:, 256:288].view(torch.float8_e4m3fn),
        cur[:, 288:].view(torch.bfloat16),
        ci.contiguous(),
        cl.contiguous(),
        o,
        l,
        scale,
        2048,
        s,
        h,
        bh,
        576,
        512,
        bn,
        False,
        True,
        dual,
        num_warps=w,
        num_stages=st,
    )
    y = torch.empty((t, heads, 512), device=q.device, dtype=q.dtype)
    m = torch.empty((t, heads), device=q.device, dtype=torch.float32)
    end = _finish[(t, heads // 4)](o, l, y, m, valid, h, heads, s, dual, 4, num_warps=4)
    if stats is not None:
        stats.extend([kernel, end])
    return y, m
