"""Specialization of the V4.1 1214 TP8 Engram table for contiguous heads.

No change to prime moduli or the hash offsets. Every rank owns the complete
ranges of three successive heads. One canonical zero-index record from rank
0 per destination reproduces padding, even for nonzero head columns.
"""

import json, os
from pathlib import Path
import torch, torch.distributed as dist
import triton
import triton.language as tl

MODE = int(os.environ.get("METAINFER_DSV41_HASH_HEADS", "0"))
assert MODE in (0, 1, 2)
ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
QUALIFIED = set()
VETO = set()
CAPTURES = set()


def partition(layout, i, rank):
    if not (
        MODE
        and layout.n_heads == 8
        and layout.head_dim == 256
        and layout.max_ngram_size == 4
        and tuple(layout.layer_ids) == (1, 14)
        and tuple(layout.num_embeddings) == (384006168, 384016682)
    ):
        return None
    sizes = [p for group in layout.primes[i] for p in group]
    assert len(sizes) == 24 and 0 <= rank < 8 and all(p > 0 for p in sizes)
    assert sum(sizes) == layout.num_embeddings[i]
    return sum(sizes[: 3 * rank]), sum(sizes[: 3 * rank + 3])


@triton.jit
def _heads(W, S, I, P, LO, HI, H0, N, RP: tl.constexpr, D: tl.constexpr, G: tl.constexpr):
    # RP == 8 sends each peer the rows it needs. RP == 1 packs all
    # replicated token positions for a single gather.
    tid = tl.program_id(0).to(tl.int64)
    nr = N * 3 + 1
    dest = tid // nr
    loc = tid - dest * nr
    token = loc // 3
    head = H0 + loc % 3
    pos = (dest * N + token) * 24 + head
    idx = tl.load(I + pos, mask=loc < nr - 1, other=0).to(tl.int64)
    inside = (idx >= LO) & (idx < HI)
    src = tl.where(inside, idx - LO, 0)
    w = W.to(tl.int64).to(tl.pointer_type(tl.uint8))
    s = S.to(tl.int64).to(tl.pointer_type(tl.uint8))
    j = tl.arange(0, D)
    r = tl.arange(0, G)
    data = tl.load(w + src * D + j, mask=inside, other=0)
    scales = tl.load(s + src * G + r, mask=inside, other=0)
    base = dest * nr * (D + G)
    tl.store(P + base + loc * D + j, data)
    tl.store(P + base + nr * D + loc * G + r, scales)


@triton.jit
def _decode(P, I, V, N, D: tl.constexpr, G: tl.constexpr, B: tl.constexpr, ZERO: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < N * 24 * D
    nr = N * 3 + 1
    v = i // D
    c = i % D
    src = (v // 3) % 8
    item = v // 24 * 3 + v % 3
    zero = tl.load(I + v, mask=valid, other=0) == 0
    base = tl.where(zero, 0, src * nr * (D + G))
    row = tl.where(zero, nr - 1, item)
    w = P.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
    vals = tl.load(w + base + row * D + c, mask=valid, other=0.0).to(tl.float32)
    exp = tl.load(P + base + nr * D + row * G + c // 32, mask=valid, other=0).to(tl.int32)
    scale = tl.where(exp == 0, ZERO, (exp << 23).to(tl.float32, bitcast=True))
    z = (vals * scale).to(tl.bfloat16).to(tl.uint16, bitcast=True)
    tl.store(V + i, tl.where(z == 32768, 0, z), mask=valid)


def lookup(table, ids, rows, rank, cp, group):
    peers = 8 if cp else 1
    assert ids.shape == (peers * rows, 24) and ids.is_contiguous()
    width = (3 * rows + 1) * 264
    packet = torch.empty((peers, width), device=ids.device, dtype=torch.uint8)
    _heads[((3 * rows + 1) * peers,)](
        *table._table_ptrs(),
        ids,
        packet,
        table.row_start,
        table.row_start + table.rows,
        3 * rank,
        rows,
        peers,
        256,
        8,
        num_warps=2,
    )
    received = packet.new_empty((8, width))
    if cp:
        dist.all_to_all_single(received, packet, group=group.device_group)
        local = ids[rank * rows : (rank + 1) * rows]
    else:
        group.all_gather_into_tensor(received, packet)
        local = ids
    out = torch.empty((rows, 24, 256), device=ids.device, dtype=torch.bfloat16)
    _decode[(triton.cdiv(rows * 24 * 256, 1024),)](
        received, local, out.view(torch.int16), rows, 256, 8, 1024, 2.0**-127, num_warps=4
    )
    return out


def try_heads(table, indices, batch, cp):
    """Entry from CP prefill after index gathering, or from the TP verify lookup."""
    if not getattr(table, "head_shard", False):
        return None
    from sglang.srt import dsv41_schedule

    if cp:
        if dsv41_schedule.CONFIG["engram"] != 3:
            return None
    else:
        if MODE != 2 or batch is None or not batch.forward_mode.is_target_verify():
            return None
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.distributed import get_tp_group

    p = get_parallel()
    if (
        p.pp_size != 1
        or p.dp_size != 1
        or p.tp_size != 8
        or p.attn_cp_size != 8
        or p.tp_rank != p.attn_cp_rank
        or not indices.is_cuda
        or indices.ndim != 2
        or indices.shape[1] != 24
        or indices.dtype not in (torch.int32, torch.int64)
        or table.dim != 256
        or table._shared
        or table.host_table is None
        or table.weight.dtype != torch.float8_e4m3fn
        or table.scale.dtype != torch.float8_e8m0fnu
        or not table.weight.is_contiguous()
        or not table.scale.is_contiguous()
        or table.scale.shape != (table.rows, 8)
        or table.weight.shape != (table.rows, 256)
    ):
        return None
    rows = indices.shape[0] // (8 if cp else 1)
    if cp and (not 64 <= rows <= 4096 or indices.shape[0] != rows * 8):
        return None
    if not cp and not 1 <= rows <= 384:
        return None
    rank = p.tp_rank
    group = p.attn_cp_group if cp else get_tp_group()
    assert group.world_size == 8 and group.rank_in_group == rank
    key = (table.head_layer, cp, (0 if rows <= 512 else 1 if rows <= 2048 else 2) if cp else rows)
    if key in VETO:
        return None
    capture = torch.cuda.is_current_stream_capturing()
    if capture:
        if cp or key not in QUALIFIED:
            return None
        if key not in CAPTURES:
            CAPTURES.add(key)
            with (ROOT / f"hashheads-{rank}.jsonl").open("a") as h:
                print(json.dumps(dict(event="capture", key=key)), file=h)
    ids = indices.contiguous()
    result = lookup(table, ids, rows, rank, cp, group)
    if not capture and (key not in QUALIFIED or dsv41_schedule.diagnostic(ROOT / "prefill-check")):
        ref = table._lookup(indices)
        if cp:
            ref = ref[rank * rows : (rank + 1) * rows]
        assert ref.shape == result.shape
        diff = (ref.view(torch.int16) != result.view(torch.int16)).sum()
        dist.all_reduce(diff, group=group.device_group)
        bad = int(diff.item())
        with (ROOT / f"hashheads-{rank}.jsonl").open("a") as h:
            print(
                json.dumps(
                    dict(
                        event="compare",
                        key=key,
                        rows=rows,
                        checked=result.numel() * 8,
                        bad=bad,
                        lo=table.row_start,
                        size=table.rows,
                    )
                ),
                file=h,
            )
        if bad:
            VETO.add(key)
        else:
            QUALIFIED.add(key)
        return ref
    return result
