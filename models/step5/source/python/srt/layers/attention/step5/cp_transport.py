from __future__ import annotations

from os import getenv as _step5_getenv
_step5_role = _step5_getenv("METAINFER_ROLE")
if _step5_role not in ("prefill", "decode"):
    raise RuntimeError("Step5 requires METAINFER_ROLE=prefill or METAINFER_ROLE=decode")

import os
import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl
@triton.jit
def _quant_fp8_packed_row_kernel(
    X,  # [M, K] bf16
    OutBuf,  # [M, ROW_BYTES] uint8 (first K bytes = fp8, next (K//G)*4 bytes = fp32 scales)
    M,
    K: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    X_ROW_STRIDE,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    g = tl.arange(0, NG)
    c = tl.arange(0, G)
    x = tl.load(X + row * X_ROW_STRIDE + g[:, None] * G + c[None, :]).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    scale = tl.maximum(amax, 1e-12) / 448.0
    q = (x / scale[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    row_base = OutBuf + row * ROW_BYTES
    tl.store(row_base + g[:, None] * G + c[None, :], q)
    s_ptr = (row_base + K).to(tl.pointer_type(tl.float32))
    tl.store(s_ptr + g, scale)
@triton.jit
def _dequant_fp8_packed_row_kernel(
    InBuf,  # [M, ROW_BYTES] uint8
    Y,  # [M, K] bf16
    M,
    K: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    g = tl.arange(0, NG)
    c = tl.arange(0, G)
    row_base = InBuf + row * ROW_BYTES
    q = tl.load(row_base + g[:, None] * G + c[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    s_ptr = (row_base + K).to(tl.pointer_type(tl.float32))
    scale = tl.load(s_ptr + g)
    tl.store(Y + row * K + g[:, None] * G + c[None, :], (q * scale[:, None]).to(tl.bfloat16))
@triton.jit
def _sum_fp8_ranks_packed_row_kernel(
    InBuf,  # [WS * R, ROW_BYTES] uint8
    Y,  # [R, K] bf16
    R,
    K: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    WS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= R:
        return
    g = tl.arange(0, NG)
    c = tl.arange(0, G)
    acc = tl.zeros((NG, G), dtype=tl.float32)
    for rank in tl.static_range(WS):
        row_base = InBuf + (rank * R + row) * ROW_BYTES
        q = tl.load(row_base + g[:, None] * G + c[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        s_ptr = (row_base + K).to(tl.pointer_type(tl.float32))
        scale = tl.load(s_ptr + g)
        acc += q * scale[:, None]
    tl.store(Y + row * K + g[:, None] * G + c[None, :], acc.to(tl.bfloat16))
@triton.jit
def _pack_kv_fp8_kernel(
    K_ptr,  # [T, H, D] bf16
    V_ptr,  # [T, H, D] bf16
    OutBuf,  # [T, ROW_BYTES] uint8: [K_fp8 (H*D), V_fp8 (H*D), K_s (H*4), V_s (H*4)]
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    K_T_STRIDE,
    K_H_STRIDE,
    V_T_STRIDE,
    V_H_STRIDE,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    h = tl.arange(0, H)
    d0 = tl.arange(0, 128)
    d1 = tl.arange(0, 64)
    k_base = t * K_T_STRIDE + h[:, None] * K_H_STRIDE
    v_base = t * V_T_STRIDE + h[:, None] * V_H_STRIDE

    k0 = tl.load(K_ptr + k_base + d0[None, :]).to(tl.float32)
    k1 = tl.load(K_ptr + k_base + 128 + d1[None, :]).to(tl.float32)
    k_amax = tl.maximum(tl.max(tl.abs(k0), axis=1), tl.max(tl.abs(k1), axis=1))
    k_scale = tl.maximum(k_amax, 1e-12) / 448.0
    k0_q = (k0 / k_scale[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    k1_q = (k1 / k_scale[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)

    v0 = tl.load(V_ptr + v_base + d0[None, :]).to(tl.float32)
    v1 = tl.load(V_ptr + v_base + 128 + d1[None, :]).to(tl.float32)
    v_amax = tl.maximum(tl.max(tl.abs(v0), axis=1), tl.max(tl.abs(v1), axis=1))
    v_scale = tl.maximum(v_amax, 1e-12) / 448.0
    v0_q = (v0 / v_scale[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    v1_q = (v1 / v_scale[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)

    row_base = OutBuf + t * ROW_BYTES
    tl.store(row_base + h[:, None] * D + d0[None, :], k0_q)
    tl.store(row_base + h[:, None] * D + 128 + d1[None, :], k1_q)
    v_off = H * D
    tl.store(row_base + v_off + h[:, None] * D + d0[None, :], v0_q)
    tl.store(row_base + v_off + h[:, None] * D + 128 + d1[None, :], v1_q)
    ks_ptr = (row_base + 2 * H * D).to(tl.pointer_type(tl.float32))
    vs_ptr = (row_base + 2 * H * D + H * 4).to(tl.pointer_type(tl.float32))
    tl.store(ks_ptr + h, k_scale)
    tl.store(vs_ptr + h, v_scale)
@triton.jit
def _unpack_kv_fp8_to_bf16_kernel(
    InBuf,  # [T, ROW_BYTES] uint8
    K_out,  # [T, H, D] bf16
    V_out,  # [T, H, D] bf16
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    h = tl.arange(0, H)
    d0 = tl.arange(0, 128)
    d1 = tl.arange(0, 64)
    row_base = InBuf + t * ROW_BYTES
    v_off = H * D
    ks_ptr = (row_base + 2 * H * D).to(tl.pointer_type(tl.float32))
    vs_ptr = (row_base + 2 * H * D + H * 4).to(tl.pointer_type(tl.float32))
    k_scale = tl.load(ks_ptr + h)
    v_scale = tl.load(vs_ptr + h)

    k0 = tl.load(row_base + h[:, None] * D + d0[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    k1 = tl.load(row_base + h[:, None] * D + 128 + d1[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    v0 = tl.load(row_base + v_off + h[:, None] * D + d0[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    v1 = tl.load(row_base + v_off + h[:, None] * D + 128 + d1[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32)

    out_base = (t * H + h[:, None]) * D
    tl.store(K_out + out_base + d0[None, :], (k0 * k_scale[:, None]).to(tl.bfloat16))
    tl.store(K_out + out_base + 128 + d1[None, :], (k1 * k_scale[:, None]).to(tl.bfloat16))
    tl.store(V_out + out_base + d0[None, :], (v0 * v_scale[:, None]).to(tl.bfloat16))
    tl.store(V_out + out_base + 128 + d1[None, :], (v1 * v_scale[:, None]).to(tl.bfloat16))
@triton.jit
def _scatter_packed_kv_fp8_kernel(
    InBuf,  # [T, ROW_BYTES] uint8
    Loc,  # [T] int64
    K_pool,  # [slots, H, D] uint8 view of float8_e4m3fn
    V_pool,  # [slots, H, D] uint8 view of float8_e4m3fn
    KS_pool,  # [slots, H] fp32
    VS_pool,  # [slots, H] fp32
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    slot = tl.load(Loc + t).to(tl.int64)
    h = tl.arange(0, H)
    d0 = tl.arange(0, 128)
    d1 = tl.arange(0, 64)
    row_base = InBuf + t * ROW_BYTES
    v_off = H * D
    k0 = tl.load(row_base + h[:, None] * D + d0[None, :])
    k1 = tl.load(row_base + h[:, None] * D + 128 + d1[None, :])
    v0 = tl.load(row_base + v_off + h[:, None] * D + d0[None, :])
    v1 = tl.load(row_base + v_off + h[:, None] * D + 128 + d1[None, :])
    ks_ptr = (row_base + 2 * H * D).to(tl.pointer_type(tl.float32))
    vs_ptr = (row_base + 2 * H * D + H * 4).to(tl.pointer_type(tl.float32))
    k_scale = tl.load(ks_ptr + h)
    v_scale = tl.load(vs_ptr + h)

    pool_base = (slot * H + h[:, None]) * D
    tl.store(K_pool + pool_base + d0[None, :], k0)
    tl.store(K_pool + pool_base + 128 + d1[None, :], k1)
    tl.store(V_pool + pool_base + d0[None, :], v0)
    tl.store(V_pool + pool_base + 128 + d1[None, :], v1)
    tl.store(KS_pool + slot * H + h, k_scale)
    tl.store(VS_pool + slot * H + h, v_scale)
def cp_kv_fp8_enabled() -> bool:
    return (
        os.environ.get("METAINFER_STEP5_ENABLE_CP_KV_FP8", "0") == "1"
        and os.environ.get("SGLANG_ENABLE_DETERMINISTIC_INFERENCE") != "1"
    )
def pack_kv_fp8(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    T, H, D = k.shape
    assert D == 192 and H in (1, 2, 4)
    row_bytes = 2 * H * D + 2 * H * 4
    out = torch.empty((T, row_bytes), dtype=torch.uint8, device=k.device)
    if T > 0:
        _pack_kv_fp8_kernel[(T,)](
            k, v, out, T, H, D, row_bytes,
            k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            num_warps=4,
        )
    return out
def unpack_kv_fp8_to_bf16(
    packed: torch.Tensor, num_kv_heads: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    T = packed.shape[0]
    row_bytes = packed.shape[1]
    k_out = torch.empty((T, num_kv_heads, head_dim), dtype=torch.bfloat16, device=packed.device)
    v_out = torch.empty((T, num_kv_heads, head_dim), dtype=torch.bfloat16, device=packed.device)
    if T > 0:
        _unpack_kv_fp8_to_bf16_kernel[(T,)](
            packed, k_out, v_out, T, num_kv_heads, head_dim, row_bytes, num_warps=4
        )
    return k_out, v_out
def scatter_packed_kv_fp8_to_pool(
    packed: torch.Tensor,
    loc: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    ks_pool: torch.Tensor,
    vs_pool: torch.Tensor,
) -> None:
    T = packed.shape[0]
    if T == 0:
        return
    H, D = k_pool.shape[1], k_pool.shape[2]
    row_bytes = packed.shape[1]
    _scatter_packed_kv_fp8_kernel[(T,)](
        packed,
        loc,
        k_pool.view(torch.uint8),
        v_pool.view(torch.uint8),
        ks_pool,
        vs_pool,
        T,
        H,
        D,
        row_bytes,
        num_warps=4,
    )
@triton.jit
def _dequant_fp8(X, S, Y, M, K: tl.constexpr, G: tl.constexpr, SS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < M * K
    rows = offsets // K
    cols = offsets % K
    value = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(S + rows * SS + cols // G, mask=mask, other=0.0)
    tl.store(Y + offsets, (value * scale).to(tl.bfloat16), mask=mask)
@triton.jit
def _e2m1_idx(value):
    return tl.where(
        value < 0.25,
        0,
        tl.where(
            value < 0.75,
            1,
            tl.where(
                value < 1.25,
                2,
                tl.where(
                    value < 1.75,
                    3,
                    tl.where(value < 2.5, 4, tl.where(value < 3.5, 5, tl.where(value < 5.0, 6, 7))),
                ),
            ),
        ),
    )
@triton.jit
def _quantize_fp4_kernel(X, Y, S, NG, K: tl.constexpr, G: tl.constexpr, SS: tl.constexpr, NR: tl.constexpr):
    pid = tl.program_id(0)
    gid = pid * NR + tl.arange(0, NR)
    mask = gid < NG
    row = gid // SS
    group = gid % SS
    elements = tl.arange(0, G // 2)
    base = row[:, None] * K + group[:, None] * G + 2 * elements[None, :]
    x0 = tl.load(X + base, mask=mask[:, None], other=0.0).to(tl.float32)
    x1 = tl.load(X + base + 1, mask=mask[:, None], other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x0), axis=1), tl.max(tl.abs(x1), axis=1))
    scale = tl.maximum(amax, 1e-12) / 6.0
    c0 = _e2m1_idx(tl.abs(x0) / scale[:, None]) + tl.where(x0 < 0, 8, 0)
    c1 = _e2m1_idx(tl.abs(x1) / scale[:, None]) + tl.where(x1 < 0, 8, 0)
    out = row[:, None] * (K // 2) + group[:, None] * (G // 2) + elements[None, :]
    tl.store(Y + out, (c0 + c1 * 16).to(tl.uint8), mask=mask[:, None])
    tl.store(S + row * SS + group, scale.to(tl.float16), mask=mask)
@triton.jit
def _dequant_fp4_kernel(X, S, Y, N, K: tl.constexpr, G: tl.constexpr, SS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    row = offsets // K
    col = offsets % K
    packed = tl.load(X + row * (K // 2) + col // 2, mask=mask, other=0).to(tl.int32)
    code = tl.where(col % 2 == 0, packed & 15, (packed >> 4) & 15)
    index = code & 7
    level = tl.where(
        index == 0,
        0.0,
        tl.where(
            index == 1,
            0.5,
            tl.where(
                index == 2,
                1.0,
                tl.where(
                    index == 3,
                    1.5,
                    tl.where(index == 4, 2.0, tl.where(index == 5, 3.0, tl.where(index == 6, 4.0, 6.0))),
                ),
            ),
        ),
    )
    value = tl.where(code > 7, -level, level)
    scale = tl.load(S + row * SS + col // G, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + offsets, (value * scale).to(tl.bfloat16), mask=mask)
def _log_stage(group, stage: str) -> None:
    if os.environ.get("METAINFER_STEP5_CP_DEBUG_MODE") != "fp8-stages":
        return
    key = f"_step5_fp8_stage_logged_{stage}"
    if not globals().get(key, False):
        print(f"STEP5_FP8_STAGE rank={group.rank_in_group} stage={stage}", flush=True)
        globals()[key] = True
def quantize_fp8_tensor(value: torch.Tensor):
    from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8

    return per_token_group_quant_fp8(value.contiguous(), 128)
def dequantize_fp8_tensor(value: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    if value.shape[0] == 0:
        return torch.empty_like(value, dtype=torch.bfloat16)
    rows, cols = value.shape
    value = value.view(torch.float8_e4m3fn)
    output = torch.empty((rows, cols), dtype=torch.bfloat16, device=value.device)
    _dequant_fp8[(triton.cdiv(rows * cols, 1024),)](
        value, scales, output, rows, cols, 128, scales.stride(0), 1024
    )
    return output
def transport_mode() -> str:
    mode = os.environ.get("METAINFER_STEP5_CP_MOE_TRANSPORT", "bf16").strip().lower()
    aliases = {"fp8_ag_rs": "fp8", "bf16_reduce_scatter": "bf16_rs"}
    mode = aliases.get(mode, mode)
    if mode not in ("bf16", "bf16_rs", "bf16_rs_local", "fp8", "fp4", "nvfp4_direct"):
        raise ValueError(f"Unsupported METAINFER_STEP5_CP_MOE_TRANSPORT={mode!r}")
    if mode in ("fp8", "fp4", "nvfp4_direct") and os.environ.get("SGLANG_ENABLE_DETERMINISTIC_INFERENCE") == "1":
        return "bf16_rs"
    return mode
def _per_rank_tokens(forward_batch, cp_rank: int):
    metadata = forward_batch.attn_cp_metadata
    tokens = metadata.per_rank_logical_token or metadata.per_rank_actual_token
    return tokens, tokens[cp_rank], max(tokens)

if _step5_role == "prefill":
    def gather_moe_nvfp4_direct(group, hidden_states, forward_batch, router, input_global_scale, *, shared_job=None):
        """Local router + FlashInfer NVFP4 quantize-before-gather into packed AG."""
        from flashinfer import nvfp4_block_scale_interleave
        from sglang.srt.layers.moe.topk import StandardTopKOutput
        from sglang.srt.layers.quantization.modelopt_quant import fp4_quantize

        cp_rank, cp_size = group.rank_in_group, group.world_size
        tokens, local_len, max_len = _per_rank_tokens(forward_batch, cp_rank)
        local = hidden_states[:local_len].contiguous()
        if local.shape[0] < max_len:
            local = F.pad(local, (0, 0, 0, max_len - local.shape[0]))
        rows = max_len * cp_size
        H = hidden_states.shape[1]
        x_bytes = H // 2
        sf_bytes = H // 16

        local_topk = router(local)
        topk_ids = local_topk.topk_ids.to(torch.int32).contiguous()
        topk_weights = local_topk.topk_weights.to(torch.float32).contiguous()
        k = topk_ids.shape[1]
        ids_bytes = k * 4
        w_bytes = k * 4

        if shared_job is not None and hidden_states.device.index < 4:
            shared_stream, compute_shared, shared_values = shared_job
            shared_stream.wait_stream(torch.cuda.current_stream(hidden_states.device))
            with torch.cuda.stream(shared_stream):
                shared_values.append(compute_shared(hidden_states))
            shared_job = None
        x_fp4, x_sf = fp4_quantize(local, input_global_scale, is_sf_swizzled_layout=False)
        row_bytes = x_bytes + sf_bytes + ids_bytes + w_bytes
        from sglang.srt.layers.attention.step5.fused_route_transport import pack_routes, unpack_routes
        from .compact_routes import eligible, pack16, unpack_full

        full = eligible(x_fp4, x_sf, topk_ids, topk_weights, cp_size, H, k)
        if full:
            send_buf = pack16(x_fp4, x_sf, topk_ids, topk_weights)
            row_bytes = 2352
        else:
            send_buf = pack_routes(x_fp4, x_sf, topk_ids, topk_weights)

        recv_buf = torch.empty((rows, row_bytes), dtype=torch.uint8, device=local.device)
        # PP1 launches after packing. The shared expert still reads
        # the same input and rejoins at the existing wait before the residual add.
        if shared_job is not None:
            side, compute, values = shared_job
            side.wait_stream(torch.cuda.current_stream(hidden_states.device))
        from .gather_full_routes import gather_full_routes

        recv_buf = gather_full_routes(group, recv_buf, send_buf)
        if shared_job is not None:
            with torch.cuda.stream(side):
                values.append(compute(hidden_states))

        if full:
            gathered_x, gathered_sf, gathered_ids, gathered_weights = unpack_full(recv_buf)
        else:
            gathered_x, raw_scales, gathered_ids, gathered_weights = unpack_routes(recv_buf, H, k)
            gathered_sf = nvfp4_block_scale_interleave(raw_scales)
        gathered_topk = StandardTopKOutput(
            topk_weights=gathered_weights,
            topk_ids=gathered_ids,
            router_logits=None,
        )
        return gathered_x, gathered_sf, gathered_topk, tokens, max_len

else:
    def gather_moe_nvfp4_direct(group, hidden_states, forward_batch, router, input_global_scale):
        """Local router + FlashInfer NVFP4 quantize-before-gather into packed AG."""
        from flashinfer import nvfp4_block_scale_interleave
        from sglang.srt.layers.moe.topk import StandardTopKOutput
        from sglang.srt.layers.quantization.modelopt_quant import fp4_quantize

        cp_rank, cp_size = group.rank_in_group, group.world_size
        tokens, local_len, max_len = _per_rank_tokens(forward_batch, cp_rank)
        local = hidden_states[:local_len].contiguous()
        if local.shape[0] < max_len:
            local = F.pad(local, (0, 0, 0, max_len - local.shape[0]))
        rows = max_len * cp_size
        H = hidden_states.shape[1]
        x_bytes = H // 2
        sf_bytes = H // 16

        local_topk = router(local)
        topk_ids = local_topk.topk_ids.to(torch.int32).contiguous()
        topk_weights = local_topk.topk_weights.to(torch.float32).contiguous()
        k = topk_ids.shape[1]
        ids_bytes = k * 4
        w_bytes = k * 4

        x_fp4, x_sf = fp4_quantize(local, input_global_scale, is_sf_swizzled_layout=False)
        row_bytes = x_bytes + sf_bytes + ids_bytes + w_bytes
        send_buf = torch.empty((max_len, row_bytes), dtype=torch.uint8, device=local.device)
        o0 = x_bytes
        o1 = o0 + sf_bytes
        o2 = o1 + ids_bytes
        send_buf[:, :o0].copy_(x_fp4.view(torch.uint8))
        send_buf[:, o0:o1].copy_(x_sf.view(torch.uint8))
        send_buf[:, o1:o2].copy_(topk_ids.view(torch.uint8))
        send_buf[:, o2:].copy_(topk_weights.view(torch.uint8))

        recv_buf = torch.empty((rows, row_bytes), dtype=torch.uint8, device=local.device)
        group.all_gather_into_tensor(recv_buf, send_buf)

        gathered_x = recv_buf[:, :o0].contiguous()
        gathered_sf = nvfp4_block_scale_interleave(recv_buf[:, o0:o1].contiguous())
        gathered_ids = recv_buf[:, o1:o2].contiguous().view(torch.int32)
        gathered_weights = recv_buf[:, o2:].contiguous().view(torch.float32)
        gathered_topk = StandardTopKOutput(
            topk_weights=gathered_weights,
            topk_ids=gathered_ids,
            router_logits=None,
        )
        return gathered_x, gathered_sf, gathered_topk, tokens, max_len

def gather_moe_hidden(group, hidden_states, forward_batch, *, use_fp8: bool, use_fp4: bool = False):
    """Gather equal padded rank-major MoE rows, optionally on an FP8/FP4 wire."""
    cp_rank, cp_size = group.rank_in_group, group.world_size
    tokens, local_len, max_len = _per_rank_tokens(forward_batch, cp_rank)
    local = hidden_states[:local_len]
    if local.shape[0] < max_len:
        local = F.pad(local.contiguous(), (0, 0, 0, max_len - local.shape[0]))
    elif local.stride(1) != 1:
        local = local.contiguous()
    rows = max_len * cp_size
    cols = hidden_states.shape[1]
    gathered = torch.empty(
        (rows, cols), dtype=hidden_states.dtype, device=hidden_states.device
    )
    if use_fp4 and local.shape[0] >= 256:
        if cols != 4096:
            raise ValueError("Step5 FP4 MoE transport requires hidden=4096")
        _log_stage(group, "ag_quant_start")
        group_size = 32
        scale_width = 4096 // group_size
        rows_per_block = 32
        row_bytes = 2048 + scale_width * 2
        send_buf = torch.empty((max_len, row_bytes), dtype=torch.uint8, device=local.device)
        quantized = torch.empty((max_len, 2048), dtype=torch.uint8, device=local.device)
        scales = torch.empty((max_len, scale_width), dtype=torch.float16, device=local.device)
        _quantize_fp4_kernel[(triton.cdiv(max_len * scale_width, rows_per_block),)](
            local.contiguous(), quantized, scales, max_len * scale_width, 4096, group_size, scale_width, rows_per_block
        )
        send_buf[:, :2048].copy_(quantized)
        send_buf[:, 2048:].copy_(scales.view(torch.uint8))
        recv_buf = torch.empty((rows, row_bytes), dtype=torch.uint8, device=local.device)
        group.all_gather_into_tensor(recv_buf, send_buf)
        gathered_q = recv_buf[:, :2048].contiguous()
        gathered_s = recv_buf[:, 2048:].contiguous().view(torch.float16)
        _log_stage(group, "ag_collectives_done")
        _dequant_fp4_kernel[(triton.cdiv(rows * 4096, 1024),)](
            gathered_q, gathered_s, gathered, rows * 4096, 4096, group_size, scale_width, 1024
        )
        _log_stage(group, "ag_dequant_done")
    elif use_fp8 and local.shape[0] >= 256:
        _log_stage(group, "ag_quant_start")
        group_size = 128
        num_groups = cols // group_size
        row_bytes = cols + num_groups * 4
        send_buf = torch.empty((max_len, row_bytes), dtype=torch.uint8, device=local.device)
        _quant_fp8_packed_row_kernel[(max_len,)](
            local, send_buf, max_len, cols, group_size, num_groups, row_bytes, local.stride(0), num_warps=4
        )
        recv_buf = torch.empty((rows, row_bytes), dtype=torch.uint8, device=local.device)
        group.all_gather_into_tensor(recv_buf, send_buf)
        _log_stage(group, "ag_collectives_done")
        _dequant_fp8_packed_row_kernel[(rows,)](
            recv_buf, gathered, rows, cols, group_size, num_groups, row_bytes, num_warps=4
        )
        _log_stage(group, "ag_dequant_done")
    else:
        group.all_gather_into_tensor(gathered, local.contiguous())
    return gathered, tokens, max_len

if _step5_role == "prefill":
    def reduce_scatter_moe_output(group, routed: torch.Tensor, *, use_fp8: bool) -> torch.Tensor:
        """Sum rank-major MoE partials onto this rank's padded local shard."""
        if (use_fp8 and group.world_size == 4 and routed.ndim == 2 and routed.shape[1] == 4096
                and routed.shape[0] >= 1024 and routed.shape[0] % 4 == 0 and routed.stride(1) == 1):
            from .quantized_rs import quantized_reduce_scatter
            return quantized_reduce_scatter(group, routed, bits=6, group_size=32)
        if use_fp8 and routed.shape[0] >= 256:
            world_size = group.world_size
            rows, cols = routed.shape
            local_rows = rows // world_size
            group_size = 128
            num_groups = cols // group_size
            row_bytes = cols + num_groups * 4
            if routed.stride(1) != 1:
                routed = routed.contiguous()
            _log_stage(group, "rs_quant_start")
            send_buf = torch.empty((rows, row_bytes), dtype=torch.uint8, device=routed.device)
            _quant_fp8_packed_row_kernel[(rows,)](
                routed, send_buf, rows, cols, group_size, num_groups, row_bytes, routed.stride(0), num_warps=4
            )
            recv_buf = torch.empty((rows, row_bytes), dtype=torch.uint8, device=routed.device)
            splits = [local_rows] * world_size
            dist.all_to_all_single(
                recv_buf,
                send_buf,
                output_split_sizes=splits,
                input_split_sizes=splits,
                group=group.device_group,
            )
            _log_stage(group, "rs_all_to_all_done")
            output = torch.empty(
                (local_rows, cols), dtype=routed.dtype, device=routed.device
            )
            _sum_fp8_ranks_packed_row_kernel[(local_rows,)](
                recv_buf, output, local_rows, cols, group_size, num_groups, row_bytes, world_size, num_warps=4
            )
            _log_stage(group, "rs_sum_done")
            return output
        output = torch.empty(
            (routed.shape[0] // group.world_size, routed.shape[1]),
            dtype=routed.dtype,
            device=routed.device,
        )
        group.reduce_scatter_tensor(output, routed)
        return output

else:
    def reduce_scatter_moe_output(group, routed: torch.Tensor, *, use_fp8: bool) -> torch.Tensor:
        """Sum rank-major MoE partials onto this rank's padded local shard."""
        if use_fp8 and routed.shape[0] >= 256:
            world_size = group.world_size
            rows, cols = routed.shape
            local_rows = rows // world_size
            group_size = 128
            num_groups = cols // group_size
            row_bytes = cols + num_groups * 4
            if routed.stride(1) != 1:
                routed = routed.contiguous()
            _log_stage(group, "rs_quant_start")
            send_buf = torch.empty((rows, row_bytes), dtype=torch.uint8, device=routed.device)
            _quant_fp8_packed_row_kernel[(rows,)](
                routed, send_buf, rows, cols, group_size, num_groups, row_bytes, routed.stride(0), num_warps=4
            )
            recv_buf = torch.empty((rows, row_bytes), dtype=torch.uint8, device=routed.device)
            splits = [local_rows] * world_size
            dist.all_to_all_single(
                recv_buf,
                send_buf,
                output_split_sizes=splits,
                input_split_sizes=splits,
                group=group.device_group,
            )
            _log_stage(group, "rs_all_to_all_done")
            output = torch.empty(
                (local_rows, cols), dtype=routed.dtype, device=routed.device
            )
            _sum_fp8_ranks_packed_row_kernel[(local_rows,)](
                recv_buf, output, local_rows, cols, group_size, num_groups, row_bytes, world_size, num_warps=4
            )
            _log_stage(group, "rs_sum_done")
            return output
        output = torch.empty(
            (routed.shape[0] // group.world_size, routed.shape[1]),
            dtype=routed.dtype,
            device=routed.device,
        )
        group.reduce_scatter_tensor(output, routed)
        return output
