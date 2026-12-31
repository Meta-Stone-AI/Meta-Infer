"""CP8 KV source projection. Keep the kernel's original global M and physical row.

Only the destination row for each live token survives the local matmul. A
second path, disabled by default, tries the unpadded local matmul on known
shapes. It requires bitwise agreement on every rank before using any rows.
"""

import torch
import logging
from pathlib import Path
from sglang.srt import dsv41_schedule
from sglang.srt.runtime_context import get_parallel
from sglang.srt.layers.cp.base import is_interleave
from sglang.srt.layers.cp.utils import cp_materialize_global_token_order as gather

ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
LOG = logging.getLogger(__name__)
ALLOWED = {}


def _materialize(comp, x, fb, n, rank, rows, local):
    if local:
        matrix = x.contiguous()
    else:
        matrix = x.new_zeros((n, x.shape[1]))
        matrix[rank::8].copy_(x[:rows])
    kv, score = comp.project(matrix)
    if score is not None:
        assert kv.dtype == score.dtype == torch.float32
        result = torch.cat((kv, score), dim=1)
    else:
        assert kv.dtype == x.dtype
        result = kv
    if not local:
        result = result[rank::8].contiguous()
    # CP strategy handles uneven lengths and places rows in token order.
    payload = gather(result, fb, torch.cuda.current_stream())[:n]
    if score is None:
        return payload, None
    k, s = payload.chunk(2, dim=1)
    if not comp.use_fused_gate:
        k, s = k.contiguous(), s.contiguous()
    return k, s


def _agree(out, ref):
    import torch.distributed as dist
    from sglang.srt.distributed import get_tp_group

    ok = [
        a is b
        if a is None or b is None
        else a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
        for a, b in zip(out, ref, strict=True)
    ]
    t = torch.tensor(ok, dtype=torch.int32, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=get_tp_group().device_group)
    return [bool(i) for i in t.tolist()]


def project(layer, x, fb, n, tail):
    mode = dsv41_schedule.CONFIG["project"]
    if (
        not mode
        or tail is not None
        or not 1024 <= n <= 32768
        or layer.layer_id not in (2, 8, 14, 20)
        or not fb.forward_mode.is_extend_without_speculative()
        or not is_interleave()
        or fb.encoder_swa_replay
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[-1] != 5120
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    p = get_parallel()
    c = fb.attn_cp_metadata
    if (
        p.tp_size != 8
        or p.attn_cp_size != 8
        or p.pp_size != 1
        or p.dp_size != 1
        or c is None
        or c.gather_index is not None
        or c.local_index is not None
    ):
        return None
    logical = c.per_rank_logical_token or c.per_rank_actual_token
    expected = tuple((n + 7 - i) // 8 for i in range(8))
    if (
        tuple(logical) != expected
        or tuple(c.per_rank_actual_token) != (x.shape[0],) * 8
        or x.shape[0] < expected[0]
    ):
        return None
    comp = layer.compressor
    r = p.attn_cp_rank
    # The local-M variant is opt-in and restricted to common shape classes.
    trial = bool(mode == 2 and n % 1024 == 0)
    key = (n, layer.layer_id, trial)
    ticket = key if trial else ((n - 1) // 8192, layer.layer_id, trial)
    if ALLOWED.get(ticket) is False:
        return None
    value = _materialize(comp, x, fb, n, r, logical[r], trial)
    check = dsv41_schedule.diagnostic(ROOT / "prefill-check")
    # Mode 1 preserves M, strides, dtype, weights and row, changing only
    # independent inactive rows. Qualify once per layer and length band.
    if check or ticket not in ALLOWED:
        original = gather(x.contiguous(), fb, torch.cuda.current_stream())[:n]
        ref = comp.project(original)
        match = _agree(value, ref)
        ALLOWED[ticket] = all(match)
        LOG.info(
            "CP projection validation rank=%s layer=%s rows=%s tokens=%s local=%s match=%s",
            r,
            layer.layer_id,
            x.shape[0],
            n,
            trial,
            match,
        )
        if not all(match):
            return ref
    return value
