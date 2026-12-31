"""Single-owner Engram rows. In CP8 prefill keep only the receiving rank's rows.

BF16 mode reduces the sparse owner rows to their destination. Byte mode
transfers the original E4M3/E8M0 table bytes before the one dequantization.
Unsigned SUM is a lossless selection because the shard ranges are disjoint.
"""

import json, os
from pathlib import Path
import torch
import torch.distributed as dist
import triton
import triton.language as tl

ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
SEEN = {}


@triton.jit
def _packet(W, S, I, P, LO, HI, N, D: tl.constexpr, G: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rank = row // N
    local = row - rank * N
    off = rank * N * (D + G)
    idx = tl.load(I + row).to(tl.int64)
    owner = (idx >= LO) & (idx < HI)
    loc = tl.where(owner, idx - LO, 0)
    w = W.to(tl.int64).to(tl.pointer_type(tl.uint8))
    s = S.to(tl.int64).to(tl.pointer_type(tl.uint8))
    j = tl.arange(0, D)
    v = tl.load(w + loc * D + j, mask=owner, other=0)
    tl.store(P + off + local * D + j, v)
    k = tl.arange(0, G)
    u = tl.load(s + loc * G + k, mask=owner, other=0)
    tl.store(P + off + N * D + local * G + k, u)


@triton.jit
def _materialize(P, V, N, D: tl.constexpr, G: tl.constexpr, B: tl.constexpr, ZERO: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < N * D
    w = P.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
    values = tl.load(w + i, mask=valid, other=0.0).to(tl.float32)
    exp = tl.load(P + N * D + i // 32, mask=valid, other=0).to(tl.int32)
    scale = tl.where(exp == 0, ZERO, (exp << 23).to(tl.float32, bitcast=True))
    z = (values * scale).to(tl.bfloat16).to(tl.uint16, bitcast=True)
    # The full BF16 reduction sums each owned row with seven positive zeros.
    bits = tl.where(z == 32768, 0, z)
    tl.store(V + i, bits, mask=valid)


def scatter(table, all_indices, local_rows, pg, mode):
    assert table.dim == 256 and all_indices.shape[0] == local_rows * 8
    dev = all_indices.device
    shape = (local_rows, *all_indices.shape[1:], 256)
    n = all_indices.numel() // 8
    if mode == 1:
        result = torch.empty(shape, dtype=torch.bfloat16, device=dev)
        before = table._owned_rows(all_indices)
        dist.reduce_scatter_tensor(result, before, group=pg)
        return result
    assert mode == 2 and table.scale.shape[1] == 8 and table.weight.shape == (table.rows, 256)
    packed = torch.empty((8 * n, 264), dtype=torch.uint8, device=dev)
    _packet[(8 * n,)](
        *table._table_ptrs(),
        all_indices.reshape(-1),
        packed,
        table.row_start,
        table.row_start + table.rows,
        n,
        256,
        8,
        num_warps=2,
    )
    received = torch.empty((n, 264), dtype=torch.uint8, device=dev)
    dist.reduce_scatter_tensor(received, packed, group=pg)
    out = torch.empty(shape, dtype=torch.bfloat16, device=dev)
    _materialize[(triton.cdiv(n * 256, 1024),)](
        received, out.view(torch.int16), n, 256, 8, 1024, 2.0**-127, num_warps=4
    )
    return out


def try_cp(table, indices, start, rows, parallel):
    from sglang.srt import dsv41_schedule

    mode = dsv41_schedule.CONFIG["engram"]
    if (
        mode not in (1, 2)
        or parallel.pp_size != 1
        or parallel.dp_size != 1
        or parallel.tp_size != 8
        or parallel.attn_cp_size != 8
        or parallel.attn_cp_rank != parallel.tp_rank
        or not 64 <= rows <= 4096
        or indices.shape[0] != 8 * rows
        or not indices.is_cuda
        or table.dim != 256
        or not table.rows
        or table.host_table is None
        or table._shared
        or table.weight.dtype != torch.float8_e4m3fn
        or not table.weight.is_contiguous()
        or table.scale.dtype != torch.float8_e8m0fnu
        or not table.scale.is_contiguous()
        or table.scale.shape != (table.rows, 8)
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    pg = parallel.attn_cp_group.device_group
    key = (mode, id(table), 0 if rows <= 512 else 1 if rows <= 2048 else 2)
    if SEEN.get(key) is False:
        return None
    result = scatter(table, indices, rows, pg, mode)
    if key not in SEEN or dsv41_schedule.diagnostic(ROOT / "prefill-check"):
        ref = table._lookup(indices)[start : start + rows]
        diff = (ref.view(torch.int16) != result.view(torch.int16)).sum()
        dist.all_reduce(diff, group=pg)
        mismatch = int(diff.item())
        SEEN[key] = mismatch == 0
        with (ROOT / f"engram-{parallel.tp_rank}.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        mode=mode,
                        rows=rows,
                        table=table.rows,
                        mismatch=mismatch,
                        compared=result.numel() * 8,
                        local=indices.numel() // 8,
                    )
                ),
                file=f,
            )
        if mismatch:
            return ref
    return result
