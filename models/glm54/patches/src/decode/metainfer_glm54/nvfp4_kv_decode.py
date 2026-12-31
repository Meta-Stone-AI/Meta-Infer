import torch, triton, triton.language as tl


@triton.jit
def _packed(
    q_ptr,
    kv_ptr,
    scale_ptr,
    rope_ptr,
    idx_ptr,
    len_ptr,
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
    k_len = tl.load(len_ptr + t)
    sid = tl.program_id(2)
    dst = t64 * SPLITS + sid
    for k0 in tl.range(sid * BLOCK_N, k_len, BLOCK_N * SPLITS):
        idx = tl.load(idx_ptr + t64 * topk + k0 + n, mask=(k0 + n) < k_len, other=-1)
        valid = idx > 0
        if IDX64:
            row = tl.where(valid, idx, 0).to(tl.int64)
        else:
            row = tl.where(valid, idx, 0)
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


# ---------------------------------------------------------------------------


@triton.jit
def _combine(O, L, Y, M, H: tl.constexpr, S: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1) * B + tl.arange(0, B)
    p = tl.arange(0, S)
    row = (t * S + p[:, None]) * H + h[None, :]
    l = tl.load(L + row)
    m = tl.max(l, 0)
    mx = tl.where(m == -float("inf"), 0.0, m)
    w = tl.exp(l - mx[None, :])
    z = tl.sum(w, 0)
    z = tl.where(z == 0.0, 1.0, z)
    d = tl.arange(0, 512)
    a = tl.load(O + row[:, :, None] * 512 + d[None, None, :]).to(tl.float32)
    y = tl.sum(a * w[:, :, None], 0) / z[:, None]
    tl.store(Y + (t * H + h[:, None]) * 512 + d[None, :], y)
    tl.store(M + t * H + h, m + tl.log(z))


def direct(q, kv, ids, lens, sm_scale, config=(16, 32, 4, 2, 1)):
    h, b, w, st, S = config
    T, H, D = q.shape
    assert q.is_contiguous() and kv.is_contiguous() and ids.is_contiguous() and lens.is_contiguous()
    assert kv.dtype == torch.uint8 and kv.shape[-1] == 416 and D == 576 and q.dtype == torch.bfloat16
    kv = kv.view(-1, 416)
    out = torch.empty((T * S, H, 512), device=q.device, dtype=q.dtype)
    lse = torch.empty((T * S, H), device=q.device, dtype=torch.float32)
    _packed[(T, triton.cdiv(H, h), S)](
        q,
        kv,
        kv[:, 256:288].view(torch.float8_e4m3fn),
        kv[:, 288:].view(torch.bfloat16),
        ids,
        lens,
        out,
        lse,
        sm_scale,
        ids.shape[-1],
        S,
        H,
        h,
        576,
        512,
        b,
        False,
        True,
        num_warps=w,
        num_stages=st,
    )
    if S == 1:
        return out, lse
    assert H % 4 == 0 and S in (2, 4, 8)
    y = torch.empty_like(out[:T])
    m = torch.empty_like(lse[:T])
    _combine[(T, H // 4)](out, lse, y, m, H, S, 4, num_warps=4)
    return y, m


def long_bank(q, kv, ids, lens, scale):
    t = q.shape[0]
    cfg = (16, 32, 4, 2, 8) if t <= 12 else (32, 32, 4, 1, 8 if t <= 24 else 4 if t <= 48 else 2)
    return direct(q.contiguous(), kv, ids.contiguous(), lens.contiguous(), scale, cfg)
