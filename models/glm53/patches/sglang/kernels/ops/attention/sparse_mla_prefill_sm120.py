"""SM120 sparse MLA prefill （656 B/key、逐 128 维块 fp32 尺度、fp8 KV）。
   环境变量 METAINFER_GLM53_ENABLE_SPARSE_MLA_PREFILL=1 时生效；任何前提不满足或出错即返回 None，由调用方回落到 flashinfer。"""
import os
import torch
import triton
import triton.language as tl

_KS_ELEMS, _ROPE_OFF, _TILE = 164, 264, 128

# ---- 扫参热切换：/tmp/metainfer_sparse_mla_prefill.json {"warps":8,"stages":3,"blockn":32}，2s 生效，免重启 ----
import json as _json
_LAUNCH_CONFIG = {"t": 0.0, "v": (
    int(os.environ.get("METAINFER_GLM53_SPARSE_MLA_PREFILL_NUM_WARPS", "4")),
    int(os.environ.get("METAINFER_GLM53_SPARSE_MLA_PREFILL_NUM_STAGES", "2")),
    int(os.environ.get("METAINFER_GLM53_SPARSE_MLA_PREFILL_BLOCK_N", "32")),
)}

def _launch_config():
    import time as _time
    now = _time.time()
    if now - _LAUNCH_CONFIG["t"] > 2.0:
        _LAUNCH_CONFIG["t"] = now
        try:
            path = "/tmp/metainfer_sparse_mla_prefill.json"
            with open(path) as _f:
                _d = _json.load(_f)
            _LAUNCH_CONFIG["v"] = (int(_d.get("warps", _LAUNCH_CONFIG["v"][0])),
                             int(_d.get("stages", _LAUNCH_CONFIG["v"][1])),
                             int(_d.get("blockn", _LAUNCH_CONFIG["v"][2])))
        except Exception:
            pass
    return _LAUNCH_CONFIG["v"]

@triton.jit
def _sparse_mla_prefill_kernel(q_ptr, kvq_ptr, kvs_ptr, kvb_ptr, idx_ptr, len_ptr, o_ptr,
                sm_scale, topk,
                H: tl.constexpr, BLOCK_H: tl.constexpr, D_QK: tl.constexpr, D_V: tl.constexpr,
                TILE: tl.constexpr, BLOCK_N: tl.constexpr,
                KS_ELEMS: tl.constexpr, ROPE_OFF: tl.constexpr, PV_BF16: tl.constexpr,
                MASKED: tl.constexpr):
    t = tl.program_id(0)
    D_TAIL: tl.constexpr = D_QK - D_V
    h = tl.arange(0, BLOCK_H); hmask = h < H
    dc = tl.arange(0, TILE); dt = tl.arange(0, D_TAIL)
    qb = q_ptr + t * H * D_QK
    q_tail = tl.load(qb + h[:, None]*D_QK + (D_V + dt)[None, :], mask=hmask[:, None], other=0.0)  # bf16 rope，真实单位
    qc0r = tl.load(qb + h[:, None]*D_QK + (0*TILE + dc)[None, :], mask=hmask[:, None], other=0.0)
    qc1r = tl.load(qb + h[:, None]*D_QK + (1*TILE + dc)[None, :], mask=hmask[:, None], other=0.0)
    qc2r = tl.load(qb + h[:, None]*D_QK + (2*TILE + dc)[None, :], mask=hmask[:, None], other=0.0)
    qc3r = tl.load(qb + h[:, None]*D_QK + (3*TILE + dc)[None, :], mask=hmask[:, None], other=0.0)
    q_amax = tl.maximum(tl.maximum(tl.max(tl.abs(qc0r)), tl.max(tl.abs(qc1r))),
                        tl.maximum(tl.max(tl.abs(qc2r)), tl.max(tl.abs(qc3r))))
    qs_t = q_amax / 448.0                                          # 逐 token 的 q 尺度（无需外挂量化）
    m_i = tl.full([BLOCK_H], -float('inf'), tl.float32)
    l_i = tl.zeros([BLOCK_H], tl.float32)
    a0 = tl.zeros([BLOCK_H, TILE], tl.float32); a1 = tl.zeros([BLOCK_H, TILE], tl.float32)
    a2 = tl.zeros([BLOCK_H, TILE], tl.float32); a3 = tl.zeros([BLOCK_H, TILE], tl.float32)
    n = tl.arange(0, BLOCK_N)
    k_len = tl.minimum(tl.load(len_ptr + t), topk)   # seq_lens 可能是序列长度，必须钳到 topk
    for k0 in tl.range(0, k_len, BLOCK_N):
        if MASKED:
            idx = tl.load(idx_ptr + t*topk + k0 + n, mask=(k0+n) < k_len, other=-1)
            valid = idx >= 0
            row = tl.where(valid, idx, 0)
            rm = valid[:, None]
        else:
            idx = tl.load(idx_ptr + t*topk + k0 + n)
            valid = None
            row = idx
            rm = None
        kb = kvq_ptr + row[:, None]*656
        sb = kvs_ptr + row*KS_ELEMS
        qk = tl.zeros([BLOCK_H, BLOCK_N], tl.float32)
        # --- 4 段：fp8 mma + 段后块尺度 ---
        k0c = tl.load(kb + (0*TILE + dc)[None, :], mask=rm, other=0.0) if MASKED else tl.load(kb + (0*TILE + dc)[None, :])
        s0 = tl.load(sb + 128 + 0, mask=valid, other=0.0) if MASKED else tl.load(sb + 128 + 0)
        qk += tl.dot(tl.minimum(tl.maximum(qc0r/qs_t, -448.0), 448.0).to(k0c.dtype),
                     tl.trans(k0c)) * (s0*qs_t)[None, :]
        k1c = tl.load(kb + (1*TILE + dc)[None, :], mask=rm, other=0.0) if MASKED else tl.load(kb + (1*TILE + dc)[None, :])
        s1 = tl.load(sb + 128 + 1, mask=valid, other=0.0) if MASKED else tl.load(sb + 128 + 1)
        qk += tl.dot(tl.minimum(tl.maximum(qc1r/qs_t, -448.0), 448.0).to(k1c.dtype),
                     tl.trans(k1c)) * (s1*qs_t)[None, :]
        k2c = tl.load(kb + (2*TILE + dc)[None, :], mask=rm, other=0.0) if MASKED else tl.load(kb + (2*TILE + dc)[None, :])
        s2 = tl.load(sb + 128 + 2, mask=valid, other=0.0) if MASKED else tl.load(sb + 128 + 2)
        qk += tl.dot(tl.minimum(tl.maximum(qc2r/qs_t, -448.0), 448.0).to(k2c.dtype),
                     tl.trans(k2c)) * (s2*qs_t)[None, :]
        k3c = tl.load(kb + (3*TILE + dc)[None, :], mask=rm, other=0.0) if MASKED else tl.load(kb + (3*TILE + dc)[None, :])
        s3 = tl.load(sb + 128 + 3, mask=valid, other=0.0) if MASKED else tl.load(sb + 128 + 3)
        qk += tl.dot(tl.minimum(tl.maximum(qc3r/qs_t, -448.0), 448.0).to(k3c.dtype),
                     tl.trans(k3c)) * (s3*qs_t)[None, :]
        ktail = tl.load(kvb_ptr + row[:, None]*328 + (ROPE_OFF + dt)[None, :], mask=rm, other=0.0) if MASKED else tl.load(kvb_ptr + row[:, None]*328 + (ROPE_OFF + dt)[None, :])
        qk = tl.dot(q_tail, tl.trans(ktail), qk) * sm_scale   # v3: q_tail 已是 bf16 真实单位
        if MASKED:
            qk = tl.where(valid[None, :], qk, -float('inf'))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_new == -float('inf'), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        # --- V 侧：块尺度折进 p ---
        if PV_BF16:      # 反量化到 bf16 后 bf16 mma（fp8 码在 bf16 里可精确表示）
            v0 = (k0c.to(tl.float32)*s0[:, None]).to(tl.bfloat16)
            v1 = (k1c.to(tl.float32)*s1[:, None]).to(tl.bfloat16)
            v2 = (k2c.to(tl.float32)*s2[:, None]).to(tl.bfloat16)
            v3 = (k3c.to(tl.float32)*s3[:, None]).to(tl.bfloat16)
            pb = p.to(tl.bfloat16)
            a0 = a0*alpha[:, None] + tl.dot(pb, v0)
            a1 = a1*alpha[:, None] + tl.dot(pb, v1)
            a2 = a2*alpha[:, None] + tl.dot(pb, v2)
            a3 = a3*alpha[:, None] + tl.dot(pb, v3)
        else:            # 保持 fp8 mma：p 按本段 max 尺度归一（避免子正规刷零）
            f0 = 448.0/(tl.max(s0) + 1e-30); f1 = 448.0/(tl.max(s1) + 1e-30)
            f2 = 448.0/(tl.max(s2) + 1e-30); f3 = 448.0/(tl.max(s3) + 1e-30)
            a0 = a0*alpha[:, None] + tl.dot((p*s0[None, :]*f0).to(k0c.dtype), k0c)/f0
            a1 = a1*alpha[:, None] + tl.dot((p*s1[None, :]*f1).to(k1c.dtype), k1c)/f1
            a2 = a2*alpha[:, None] + tl.dot((p*s2[None, :]*f2).to(k2c.dtype), k2c)/f2
            a3 = a3*alpha[:, None] + tl.dot((p*s3[None, :]*f3).to(k3c.dtype), k3c)/f3
        m_i = m_new
    ls = tl.where(l_i == 0.0, 1.0, l_i)
    ob = o_ptr + t*H*D_V + h[:, None]*D_V
    tl.store(ob + (0*TILE + dc)[None, :], (a0/ls[:, None]).to(o_ptr.dtype.element_ty), mask=hmask[:, None])
    tl.store(ob + (1*TILE + dc)[None, :], (a1/ls[:, None]).to(o_ptr.dtype.element_ty), mask=hmask[:, None])
    tl.store(ob + (2*TILE + dc)[None, :], (a2/ls[:, None]).to(o_ptr.dtype.element_ty), mask=hmask[:, None])
    tl.store(ob + (3*TILE + dc)[None, :], (a3/ls[:, None]).to(o_ptr.dtype.element_ty), mask=hmask[:, None])




_DIAG = {"calls": 0, "used": 0, "declined": 0, "logged": 0}

def _shape_of(x):
    try:
        return tuple(x.shape) + (str(x.dtype),)
    except Exception:
        return repr(type(x))

def _decl(reason, q, k_cache, indices, topk_length, attn_sink, head_dim_v, extra_k_cache, extra_indices, extra_topk_length):
    _DIAG["declined"] += 1
    if _DIAG["logged"] < 3:
        _DIAG["logged"] += 1
        print("[sparse_mla_prefill-DECLINE] %s | q=%s kv=%s idx=%s ln=%s sink=%s d_v=%s extra_kv=%s extra_idx=%s extra_ln=%s"
              % (reason, _shape_of(q), _shape_of(k_cache), _shape_of(indices), _shape_of(topk_length),
                 _shape_of(attn_sink), head_dim_v, _shape_of(extra_k_cache), _shape_of(extra_indices),
                 _shape_of(extra_topk_length)), flush=True)
    return None

def sparse_mla_paged_attention(q, k_cache, indices, topk_length, attn_sink, head_dim_v,
                          softmax_scale, extra_k_cache, extra_indices, extra_topk_length):
    """Return (paged output, None), or None to use FlashInfer."""
    _DIAG["calls"] += 1
    if _DIAG["calls"] % 200 == 0:
        print("[sparse_mla_prefill-STAT] calls=%d used=%d declined=%d" % (_DIAG["calls"], _DIAG["used"], _DIAG["declined"]), flush=True)
    if os.environ.get("METAINFER_GLM53_ENABLE_SPARSE_MLA_PREFILL", "0") != "1":
        return None
    if attn_sink is not None or extra_k_cache is not None or extra_topk_length is not None:
        return _decl('extra/sink', q, k_cache, indices, topk_length, attn_sink, head_dim_v, extra_k_cache, extra_indices, extra_topk_length)
    q2 = q.squeeze(1) if q.ndim == 4 else q
    if q2.ndim != 3:
        return _decl('q.ndim', q, k_cache, indices, topk_length, attn_sink, head_dim_v, extra_k_cache, extra_indices, extra_topk_length)
    T, H, D = q2.shape
    if H != 16 or D != 576 or int(head_dim_v) != 512:
        return _decl('H/D/dv', q, k_cache, indices, topk_length, attn_sink, head_dim_v, extra_k_cache, extra_indices, extra_topk_length)
    kv = k_cache.view(torch.uint8) if k_cache.dtype != torch.uint8 else k_cache
    if kv.ndim != 3 or kv.shape[-1] != 656:
        return _decl('kv.layout', q, k_cache, indices, topk_length, attn_sink, head_dim_v, extra_k_cache, extra_indices, extra_topk_length)
    if not kv.is_contiguous():
        return _decl('kv.noncontig', q, k_cache, indices, topk_length, attn_sink, head_dim_v, extra_k_cache, extra_indices, extra_topk_length)
    if not q2.is_contiguous():
        q2 = q2.contiguous()
    idx = indices.squeeze(1) if indices.dim() == 3 else indices
    if idx.dim() != 2 or idx.shape[0] != T:
        return _decl('idx.shape', q, k_cache, indices, topk_length, attn_sink, head_dim_v, extra_k_cache, extra_indices, extra_topk_length)
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    if not idx.is_contiguous():
        idx = idx.contiguous()
    TOPK = idx.shape[1]
    if topk_length is None:
        ln = torch.full((T,), TOPK, dtype=torch.int32, device=q2.device)
    else:
        ln = topk_length.reshape(-1)
        if ln.numel() != T:
            return _decl('ln.shape', q, k_cache, indices, topk_length, attn_sink, head_dim_v, extra_k_cache, extra_indices, extra_topk_length)
        ln = ln.to(torch.int32)
        if not ln.is_contiguous():
            ln = ln.contiguous()
    masked = not bool((ln == TOPK).all().item())
    flat = kv.reshape(-1)
    out = torch.empty((T, H, int(head_dim_v)), dtype=torch.bfloat16, device=q2.device)
    _sparse_mla_prefill_kernel[(T,)](
        q2, flat.view(torch.float8_e4m3fn), flat.view(torch.float32), flat.view(torch.bfloat16),
        idx, ln, out, float(softmax_scale), TOPK,
        H=16, BLOCK_H=16, D_QK=576, D_V=512, TILE=_TILE, BLOCK_N=32,
        KS_ELEMS=_KS_ELEMS, ROPE_OFF=_ROPE_OFF, PV_BF16=True, MASKED=masked,
        num_warps=4, num_stages=2,
    )
    _DIAG['used'] += 1
    return (out.unsqueeze(1), None)


# ---- SGLang entry point：dsa_backend._forward_flashinfer_sparse_mla → 本函数 ----
def sparse_mla_prefill(q, kv_cache, indices, seq_lens, page_size, kv_cache_dim,
                                  qk_nope_head_dim, kv_lora_rank, qk_rope_head_dim,
                                  sm_scale, skip_softmax_threshold_scale_factor):
    """Return a [tokens, heads, 512] tensor, or None to use FlashInfer."""
    _DIAG["calls"] += 1
    if _DIAG["calls"] % 200 == 0:
        print("[sparse_mla_prefill-STAT] calls=%d used=%d declined=%d" % (_DIAG["calls"], _DIAG["used"], _DIAG["declined"]), flush=True)
    if os.environ.get("METAINFER_GLM53_ENABLE_SPARSE_MLA_PREFILL", "0") != "1":
        return None
    if skip_softmax_threshold_scale_factor is not None:
        return _decl2("skip_softmax", q, kv_cache, indices, seq_lens, page_size, kv_cache_dim,
                      qk_nope_head_dim, kv_lora_rank, qk_rope_head_dim)
    if int(kv_lora_rank) != 512:
        return _decl2("lora", q, kv_cache, indices, seq_lens, page_size, kv_cache_dim,
                      qk_nope_head_dim, kv_lora_rank, qk_rope_head_dim)
    if int(kv_cache_dim) != 656:
        return _decl2("kv_cache_dim", q, kv_cache, indices, seq_lens, page_size, kv_cache_dim,
                      qk_nope_head_dim, kv_lora_rank, qk_rope_head_dim)
    q2 = q.squeeze(1) if q.ndim == 4 else q
    if q2.ndim != 3:
        return _decl2("q.ndim", q, kv_cache, indices, seq_lens, page_size, kv_cache_dim,
                      qk_nope_head_dim, kv_lora_rank, qk_rope_head_dim)
    T, H, D = q2.shape
    if H != 16 or D != 576:
        return _decl2("q.shape", q, kv_cache, indices, seq_lens, page_size, kv_cache_dim,
                      qk_nope_head_dim, kv_lora_rank, qk_rope_head_dim)
    if _DIAG["logged"] < 4:
        _DIAG["logged"] += 1
        print("[sparse_mla_prefill-SEE] T=%d topk=%s lens=[%s..%s] nope=%s lora=%s rope=%s page=%s dim=%s"
              % (T, tuple(indices.shape), int(seq_lens.min()) if seq_lens is not None else -1,
                 int(seq_lens.max()) if seq_lens is not None else -1,
                 qk_nope_head_dim, kv_lora_rank, qk_rope_head_dim, page_size, kv_cache_dim), flush=True)
    if T <= 64:                      # 解码（T<=64）留给 flashinfer 的专用解码核
        _DIAG["decode_skip"] = _DIAG.get("decode_skip", 0) + 1
        return None
    if _DIAG.get("first_prefill") is None:
        _DIAG["first_prefill"] = 1
        print("[sparse_mla_prefill] 首次接管的预填充：T=%d topk=%d q=%s kv=%s idx=%s sm_scale=%s"
              % (T, int(indices.shape[1]), _shape_of(q2), _shape_of(kv_cache),
                 _shape_of(indices), sm_scale), flush=True)   # 不可引用 TOPK（此处未赋值）
    kv = kv_cache.view(torch.uint8) if kv_cache.dtype != torch.uint8 else kv_cache
    kv = kv.view(-1, int(page_size), int(kv_cache_dim)) if kv.ndim == 2 else kv
    if kv.ndim != 3 or kv.shape[-1] != 656 or not kv.is_contiguous():
        return _decl2("kv.layout", q, kv_cache, indices, seq_lens, page_size, kv_cache_dim,
                      qk_nope_head_dim, kv_lora_rank, qk_rope_head_dim)
    if not q2.is_contiguous():
        q2 = q2.contiguous()
    idx = indices.squeeze(1) if indices.dim() == 3 else indices
    if idx.dim() != 2 or idx.shape[0] != T:
        return _decl2("idx.shape", q, kv_cache, indices, seq_lens, page_size, kv_cache_dim,
                      qk_nope_head_dim, kv_lora_rank, qk_rope_head_dim)
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    if not idx.is_contiguous():
        idx = idx.contiguous()
    TOPK = idx.shape[1]
    ln = None
    if seq_lens is not None:
        ln = seq_lens.reshape(-1)
        if ln.numel() == T:
            ln = torch.clamp(ln.to(torch.int32), max=TOPK)
    if ln is None:
        ln = torch.full((T,), TOPK, dtype=torch.int32, device=q2.device)
    masked = not bool((ln == TOPK).all().item())
    flat = kv.reshape(-1)
    out = torch.empty((T, H, 512), dtype=torch.bfloat16, device=q2.device)
    _w, _s, _bn = _launch_config()
    _sparse_mla_prefill_kernel[(T,)](
        q2, flat.view(torch.float8_e4m3fn), flat.view(torch.float32), flat.view(torch.bfloat16),
        idx, ln, out, float(sm_scale), TOPK,
        H=16, BLOCK_H=16, D_QK=576, D_V=512, TILE=_TILE, BLOCK_N=_bn,
        KS_ELEMS=_KS_ELEMS, ROPE_OFF=_ROPE_OFF, PV_BF16=True, MASKED=masked,
        num_warps=_w, num_stages=_s,
    )
    _DIAG['used'] += 1
    return out


def _decl2(reason, q, kv_cache, indices, seq_lens, page_size, kv_cache_dim, a, b, c):
    _DIAG["declined"] += 1
    if _DIAG["logged"] < 3:
        _DIAG["logged"] += 1
        print("[sparse_mla_prefill-DECLINE2] %s | q=%s kv=%s page=%s dim=%s idx=%s lens=%s nope=%s lora=%s rope=%s"
              % (reason, _shape_of(q), _shape_of(kv_cache), page_size, kv_cache_dim,
                 _shape_of(indices), _shape_of(seq_lens), a, b, c), flush=True)
    return None
