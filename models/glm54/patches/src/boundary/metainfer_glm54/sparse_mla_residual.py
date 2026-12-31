"""SM120 sparse MLA with dense KV tile preconversion. Reuses one cast across all 2048 gathers."""

import torch, triton
import triton.language as tl


@triton.jit
def _peak(X, Peaks, N, B: tl.constexpr):
    p = tl.program_id(0)
    t = p * B + tl.arange(0, B)
    k = tl.load(X + t[:, None] * 576 + tl.arange(0, 512)[None, :], mask=t[:, None] < N, other=0.0)
    tl.store(Peaks + p, tl.max(tl.abs(k)).to(tl.float32))


@triton.jit
def _exponent(Peaks, S, N, B: tl.constexpr):
    t = tl.arange(0, B)
    peak = tl.max(tl.load(Peaks + t, mask=t < N, other=0.0))
    # 416 leaves room for the approximate log2 intrinsic at powers of two.
    sc = tl.exp2(tl.floor(tl.log2(416.0 / tl.maximum(peak, 0.015625))))
    tl.store(S, sc)


@triton.jit
def _compress(X, Y, S, DYNAMIC: tl.constexpr, TAIL: tl.constexpr):
    t = tl.program_id(0)
    d = tl.arange(0, 512)
    k = tl.load(X + t * 576 + d)
    if DYNAMIC:
        l = k.to(tl.float32) * tl.load(S)
    else:
        l = k.to(tl.float32) * 256.0
    if TAIL:
        tl.store(Y + t * 576 + d, l.to(tl.float8e4nv))
        r = tl.arange(0, 64) + 512
        tl.store(Y + t * 576 + r, tl.load(X + t * 576 + r).to(tl.float8e4nv))
    else:
        tl.store(Y + t * 512 + d, l.to(tl.float8e4nv))


@triton.jit
def _sm120_calibrated(
    Q,
    X,
    K,
    S,
    I,
    L,
    O,
    Z,
    sm_scale,
    H: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    DYNAMIC: tl.constexpr,
    TAIL: tl.constexpr,
    DOT: tl.constexpr,
    RETURN_LSE: tl.constexpr,
    KEEP: tl.constexpr,
    CORR: tl.constexpr,
):
    tid = tl.program_id(0)
    t = tid // (H // BH)
    h = (tid % (H // BH)) * BH + tl.arange(0, BH)
    d = tl.arange(0, 512)
    r = tl.arange(0, 64)
    q = tl.load(Q + (t * H + h[:, None]) * 576 + d[None, :])
    qr = tl.load(Q + (t * H + h[:, None]) * 576 + 512 + r[None, :])
    if DOT > 0:
        qs = tl.maximum(tl.max(tl.abs(q), 1).to(tl.float32), 1e-8) * (1.0 / 448.0)
        q_float = q.to(tl.float32) / qs[:, None]
        q8 = q_float.to(tl.float8e4nv)
        if CORR & 1:
            qrerr = ((q_float - q8.to(tl.float32)) * 16.0).to(tl.float8e4nv)
    if TAIL:
        qr8 = qr.to(tl.float8e4nv)
    if DYNAMIC:
        ks = 1.0 / tl.load(S)
    else:
        ks = 1.0 / 256.0
    cnt = tl.load(L + t)
    running_max = tl.full((BH,), -float("inf"), tl.float32)
    normalizer = tl.zeros((BH,), tl.float32)
    acc = tl.zeros((BH, 512), tl.float32)
    for k0 in tl.range(0, 2048, BN):
        n = k0 + tl.arange(0, BN)
        idx = tl.load(I + t * 2048 + n)
        valid = (idx >= 0) & (n < cnt)
        row = tl.where(valid, idx, 0)
        stride: tl.constexpr = 576 if TAIL else 512
        if KEEP:
            k = tl.load(
                K + row[:, None] * stride + d[None, :],
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
        else:
            k = tl.load(K + row[:, None] * stride + d[None, :], mask=valid[:, None], other=0.0)
        if DOT < 2:
            kb = (k.to(tl.float32) * ks).to(tl.bfloat16)
        if DOT > 0:
            s8 = tl.dot(q8, tl.trans(k))
            if CORR & 1:
                s8 += tl.dot(qrerr, tl.trans(k)) * (1.0 / 16.0)
            scores = s8 * qs[:, None]
            scores *= ks
        else:
            scores = tl.dot(q, tl.trans(kb))
        if TAIL:
            kr = tl.load(K + row[:, None] * 576 + 512 + r[None, :], mask=valid[:, None], other=0.0)
            scores = tl.dot(qr8, tl.trans(kr), scores)
        else:
            kr = tl.load(X + row[:, None] * 576 + 512 + r[None, :], mask=valid[:, None], other=0.0)
            scores = tl.dot(qr, tl.trans(kr), scores)
        scores = tl.where(valid[None, :], scores * (sm_scale * 1.4426950408889634), -float("inf"))
        m = tl.maximum(tl.max(scores, axis=1), running_max)
        msafe = tl.where(m == -float("inf"), 0.0, m)
        a = tl.exp2(running_max - msafe)
        p = tl.exp2(scores - msafe[:, None])
        normalizer = normalizer * a + tl.sum(p, axis=1)
        if DOT == 2:
            pv = p * 256.0
            wp = pv.to(tl.float8e4nv)
            if CORR & 2:
                wr = ((pv - wp.to(tl.float32)) * 16.0).to(tl.float8e4nv)
                update = tl.dot(wp, k) + tl.dot(wr, k) * (1.0 / 16.0)
                acc = acc * a[:, None] + update
            else:
                acc = acc * a[:, None] + tl.dot(wp, k)
        else:
            acc = acc * a[:, None] + tl.dot(p.to(tl.bfloat16), kb)
        running_max = m
    den = tl.where(normalizer > 0.0, normalizer, 1.0)
    if DOT == 2:
        acc = acc * (ks * (1.0 / 256.0))
    acc = acc * (1.0 / den[:, None])
    tl.store(O + (t * H + h[:, None]) * 512 + d[None, :], acc.to(tl.bfloat16))
    if RETURN_LSE:
        tl.store(Z + t * H + h, running_max * 0.6931471805599453 + tl.log(den))


def run(
    q,
    x,
    i,
    l,
    out,
    scale,
    bh=16,
    bn=64,
    stages=2,
    warps=4,
    dynamic=False,
    tail=False,
    dot=2,
    keep=True,
    lse=None,
    corr=0,
):
    t, h, d = q.shape
    assert d == 576 and h % bh == 0 and i.shape == (t, 2048) and 0 < x.shape[0] < 2**31 // 576
    k = torch.empty((x.shape[0], 576 if tail else 512), dtype=torch.float8_e4m3fn, device=q.device)
    if dynamic:
        blocks = triton.cdiv(x.shape[0], 16)
        peaks = torch.empty(blocks, dtype=torch.float32, device=q.device)
        s = torch.empty(1, dtype=torch.float32, device=q.device)
        _peak[(blocks,)](x, peaks, x.shape[0], 16, num_warps=4)
        _exponent[(1,)](peaks, s, blocks, triton.next_power_of_2(blocks), num_warps=8)
    else:
        s = q
    _compress[(x.shape[0],)](x, k, s, dynamic, tail, num_warps=1)
    return _sm120_calibrated[(t * (h // bh),)](
        q,
        x,
        k,
        s,
        i,
        l,
        out,
        out if lse is None else lse,
        scale,
        h,
        bh,
        bn,
        dynamic,
        tail,
        dot,
        lse is not None,
        keep,
        corr,
        num_warps=warps,
        num_stages=stages,
    )
