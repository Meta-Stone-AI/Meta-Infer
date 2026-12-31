"""MetaInfer quantized wire for the row collectives at the layer boundary (AllGather / ReduceScatter).

Why: on GLM-5.3-NVFP4 PD (A93) the boundary collectives that move hidden rows are bf16
(hidden 6144 = 12 KiB/token) and NCCL-bound — P: the CP4 interleave AllGather + ReduceScatter
(8.5% + 7.2% of the prefill kernel time), D: the DP AllGather over the 16-rank TP group (56.8%)
+ its ReduceScatter (11.4%). MetaInfer quant-AR (int8) covers only all-reduce, not these.

Wire format, one packed uint8 row per hidden row (so every collective stays ONE NCCL call —
the decode-side messages are latency-bound and a second collective for the scales would eat
the saving):

    [ H bytes of fp8-e4m3 (or int8) codes | H/G fp32 scales ]      G = 128 by default
    6144 + 48*4 = 6336 B/row  =  51.6% of bf16

  * AllGather: quantise the local rows -> all-gather packed rows -> one fused dequant kernel
    writes straight into the caller's output buffer.
  * ReduceScatter: a sum cannot be quantised in place (sum(q(p_i)) != q(sum(p_i)) and NCCL has
    no fp8 reduction), so the sum moves off the wire: quantise the local partials -> equal-split
    all-to-all of packed rows (pure movement) -> one kernel accumulates the WS partials in fp32
    in rank order. The rank's own partial is read from the bf16 input (never rounded), so only
    WS-1 of the WS partials carry quantisation error.

Numerics: per-128-group absmax scales, fp8 RN (or int8 round-half-away). Zero rows stay exact
zeros (pad rows / the zero-filled replicas of the DP gather keep their invariant). This is NOT
lossless: the consumers here are the NVFP4 MoE (whose own e2m1/per-16 activation quant is a
much coarser rounding) plus the bf16 router and shared experts, so it has to pass the quality
gate before it serves.

Contracts (all fail-open to the native collective; every condition is rank-uniform because
the collective's shapes are):
  - 2-D, contiguous, fp16/bf16 input and output; H % G == 0; world_size > 1;
  - AllGather: output == (world * rows, H);  ReduceScatter: rows % world == 0, output ==
    (rows / world, H) — output MAY alias the rank's own slice of input (the CP boundary does);
  - SGLANG_ENABLE_DETERMINISTIC_INFERENCE keeps the native path.

Env (read once per process; every rank of a group must see the same values — the launcher
must assert them, a half-on group deadlocks on mismatched collective sizes):
  METAINFER_QUANT_COMM_SITES            = off | all | comma list of sites      (default off)
        sites: cp_ag, cp_rs              P side, CP interleave boundary pair
               dp_ag, dp_rs              D side, DP gather / DP reduce-scatter over the TP group
               dp_ag_partial             dp_ag also when the gathered buffer becomes the residual
                                         (partial-sum entry)
               dp_slice                  lossless: the replicate DP gather takes its attn-TP slice
                                         instead of a reduce-scatter against zeros
        `all` = cp_ag,cp_rs,dp_ag,dp_ag_partial,dp_rs,dp_slice
  METAINFER_QUANT_COMM_DTYPE        = fp8 | int8                            (default fp8)
  METAINFER_QUANT_COMM_GROUP_SIZE      = quant group along hidden, power of two (default 128)
  METAINFER_QUANT_COMM_MIN_ROWS   = local-row floor (AG: rows per rank; RS: output rows) (default 1)
  METAINFER_QUANT_COMM_MIN_ROWS_<SITE>  per-site override of the floor
  METAINFER_QUANT_COMM_PRESERVE_RESIDUAL = 1: after a dp_ag_partial gather, restore this rank's own DP
                                 slot to the exact bf16 rows (one extra attn-TP all-gather when
                                 attn TP > 1), so the residual stream never takes the wire's
                                 rounding (default 1)
  METAINFER_QUANT_COMM_ENABLE_DRAFT      = 1 to also quantise inside the speculative draft forward (default 0)
  METAINFER_QUANT_COMM_CHECK_INTERVAL      = N > 0: every N-th eager (non-capturing) call also runs the native
                                 collective and logs the relative L2 error (debug; costs a sync)
"""

import functools
import logging
import os
from typing import Callable, Dict, Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

TAG = "METAINFER-QUANTIZED-COLLECTIVES"
SITES = ("cp_ag", "cp_rs", "dp_ag", "dp_ag_partial", "dp_rs", "dp_slice")
_FP8_MAX = 448.0
_INT8_MAX = 127.0
_GPB = 8  # quant groups per program: an [8, 128] tile per program at G=128

_stats: Dict[str, Dict[str, int]] = {s: {"q": 0, "skip": 0} for s in SITES}


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
@triton.jit
def _qcomm_pack_kernel(
    X,
    P,
    x_stride,
    p_stride,
    H: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    GPB: tl.constexpr,
    INT8: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1) * GPB + tl.arange(0, GPB)
    gm = g < NG
    c = g[:, None] * G + tl.arange(0, G)[None, :]
    m = gm[:, None]
    x = tl.load(X + row * x_stride + c, mask=m, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    if INT8:
        s = tl.maximum(amax, 1e-30) / 127.0
        v = tl.minimum(tl.maximum(x / s[:, None], -127.0), 127.0)
        b = tl.where(v >= 0, v + 0.5, v - 0.5).to(tl.int8).to(tl.uint8, bitcast=True)
    else:
        s = tl.maximum(amax, 1e-30) / 448.0
        v = tl.minimum(tl.maximum(x / s[:, None], -448.0), 448.0)
        b = v.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    prow = P + row * p_stride
    tl.store(prow + c, b, mask=m)
    tl.store((prow + H).to(tl.pointer_type(tl.float32)) + g, s, mask=gm)


@triton.jit
def _qcomm_dequant_tile(P, prow_off, c, g, m, gm, H: tl.constexpr, INT8: tl.constexpr):
    prow = P + prow_off
    b = tl.load(prow + c, mask=m, other=0)
    if INT8:
        v = b.to(tl.int8, bitcast=True).to(tl.float32)
    else:
        v = b.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    s = tl.load((prow + H).to(tl.pointer_type(tl.float32)) + g, mask=gm, other=0.0)
    return v * s[:, None]


@triton.jit
def _qcomm_unpack_kernel(
    P,
    Y,
    p_stride,
    y_stride,
    H: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    GPB: tl.constexpr,
    INT8: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1) * GPB + tl.arange(0, GPB)
    gm = g < NG
    c = g[:, None] * G + tl.arange(0, G)[None, :]
    m = gm[:, None]
    val = _qcomm_dequant_tile(P, row * p_stride, c, g, m, gm, H, INT8)
    tl.store(Y + row * y_stride + c, val.to(Y.dtype.element_ty), mask=m)


@triton.jit
def _qcomm_unpack_sum_kernel(
    P,
    X,
    Y,
    R,
    self_rank,
    p_stride,
    x_stride,
    y_stride,
    H: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    GPB: tl.constexpr,
    WS: tl.constexpr,
    INT8: tl.constexpr,
    SELF_EXACT: tl.constexpr,
):
    # One program per (output row, group block). Partials are stacked with a row stride of R
    # (the shard height) in rank order — a fixed order, so the result is reproducible.
    # Y may alias X's own-rank slice: this program reads X[self_rank*R + row, c] before it
    # stores Y[row, c], and no other program touches those addresses.
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1) * GPB + tl.arange(0, GPB)
    gm = g < NG
    c = g[:, None] * G + tl.arange(0, G)[None, :]
    m = gm[:, None]
    acc = tl.zeros((GPB, G), dtype=tl.float32)
    for s in tl.static_range(WS):
        r = s * R + row
        part = _qcomm_dequant_tile(P, r * p_stride, c, g, m, gm, H, INT8)
        if SELF_EXACT:
            if s == self_rank:
                part = tl.load(X + r * x_stride + c, mask=m, other=0.0).to(tl.float32)
        acc += part
    tl.store(Y + row * y_stride + c, acc.to(Y.dtype.element_ty), mask=m)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _cfg():
    raw = os.environ.get("METAINFER_QUANT_COMM_SITES", "off").strip().lower()
    if raw in ("", "0", "off", "none"):
        sites = frozenset()
    elif raw == "all":
        sites = frozenset(SITES)
    else:
        sites = frozenset(s.strip() for s in raw.split(",") if s.strip())
        unknown = sites - set(SITES)
        if unknown:
            raise ValueError(
                f"[{TAG}] unknown site(s) in METAINFER_QUANT_COMM_SITES: {sorted(unknown)}; "
                f"known: {SITES}"
            )
    fmt = os.environ.get("METAINFER_QUANT_COMM_DTYPE", "fp8").strip().lower()
    if fmt not in ("fp8", "int8"):
        raise ValueError(f"[{TAG}] METAINFER_QUANT_COMM_DTYPE={fmt!r}: expected fp8 | int8")
    group = int(os.environ.get("METAINFER_QUANT_COMM_GROUP_SIZE", "128"))
    if group < 16 or group & (group - 1):
        raise ValueError(f"[{TAG}] METAINFER_QUANT_COMM_GROUP_SIZE={group}: power of two >= 16")
    floor = int(os.environ.get("METAINFER_QUANT_COMM_MIN_ROWS", "1"))
    min_rows = {
        s: int(os.environ.get(f"METAINFER_QUANT_COMM_MIN_ROWS_{s.upper()}", str(floor)))
        for s in SITES
    }
    cfg = {
        "sites": sites,
        "int8": fmt == "int8",
        "fmt": fmt,
        "group": group,
        "min_rows": min_rows,
        "draft": os.environ.get("METAINFER_QUANT_COMM_ENABLE_DRAFT", "0") == "1",
        "residual_exact": os.environ.get("METAINFER_QUANT_COMM_PRESERVE_RESIDUAL", "1") == "1",
        "check": int(os.environ.get("METAINFER_QUANT_COMM_CHECK_INTERVAL", "0")),
    }
    if sites:
        logger.info(
            "[%s] enabled sites=%s fmt=%s group=%d min_rows=%s draft=%s "
            "residual_exact=%s check=%d",
            TAG,
            ",".join(sorted(sites)),
            fmt,
            group,
            {s: min_rows[s] for s in sorted(sites)},
            cfg["draft"],
            cfg["residual_exact"],
            cfg["check"],
        )
    return cfg


def enabled(site: str) -> bool:
    return site in _cfg()["sites"]


def residual_exact() -> bool:
    return _cfg()["residual_exact"]


def stats() -> Dict[str, Dict[str, int]]:
    return {s: dict(v) for s, v in _stats.items()}


def _deterministic_on() -> bool:
    try:
        from sglang.srt.environ import envs

        return bool(envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get())
    except Exception:
        return False


def _in_draft() -> bool:
    try:
        from sglang.srt.runtime_context import get_flags

        return bool(get_flags().moe.speculative_context)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Group-agnostic building blocks (also used by the tests / microbenchmark)
# ---------------------------------------------------------------------------
def packed_row_bytes(hidden: int, group: int = 128) -> int:
    return hidden + (hidden // group) * 4


def pack_rows(
    x: torch.Tensor, group: int = 128, int8: bool = False, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """[rows, H] fp16/bf16 -> [rows, H + H/group*4] uint8 packed rows."""
    rows, hidden = x.shape
    ng = hidden // group
    if out is None:
        out = torch.empty(
            (rows, packed_row_bytes(hidden, group)), dtype=torch.uint8, device=x.device
        )
    if rows:
        _qcomm_pack_kernel[(rows, triton.cdiv(ng, _GPB))](
            x, out, x.stride(0), out.stride(0), hidden, group, ng, _GPB, int8
        )
    return out


def unpack_rows(
    packed: torch.Tensor, out: torch.Tensor, group: int = 128, int8: bool = False
) -> torch.Tensor:
    rows, hidden = out.shape
    ng = hidden // group
    if rows:
        _qcomm_unpack_kernel[(rows, triton.cdiv(ng, _GPB))](
            packed, out, packed.stride(0), out.stride(0), hidden, group, ng, _GPB, int8
        )
    return out


def unpack_sum_rows(
    recv: torch.Tensor,
    out: torch.Tensor,
    world: int,
    self_rank: int,
    self_src: Optional[torch.Tensor] = None,
    group: int = 128,
    int8: bool = False,
) -> torch.Tensor:
    """out[r] = sum_s partial_s[r] in fp32, rank order. recv is [world * R, packed] (rank s's
    rows at [s*R, (s+1)*R)). With self_src ([world * R, H], the bf16 input), the own-rank
    partial is read exact instead of from recv."""
    r_rows, hidden = out.shape
    ng = hidden // group
    if r_rows:
        src = self_src if self_src is not None else out
        _qcomm_unpack_sum_kernel[(r_rows, triton.cdiv(ng, _GPB))](
            recv,
            src,
            out,
            r_rows,
            self_rank,
            recv.stride(0),
            src.stride(0),
            out.stride(0),
            hidden,
            group,
            ng,
            _GPB,
            world,
            int8,
            self_src is not None,
        )
    return out


def quant_all_gather(
    output: torch.Tensor,
    input_: torch.Tensor,
    world: int,
    all_gather_fn: Callable[[torch.Tensor, torch.Tensor], None],
    group: int = 128,
    int8: bool = False,
) -> torch.Tensor:
    rows, hidden = input_.shape
    send = pack_rows(input_, group, int8)
    recv = torch.empty((world * rows, send.shape[1]), dtype=torch.uint8, device=send.device)
    all_gather_fn(recv, send)
    return unpack_rows(recv, output, group, int8)


def quant_reduce_scatter(
    output: torch.Tensor,
    input_: torch.Tensor,
    world: int,
    rank: int,
    all_to_all_fn: Callable[[torch.Tensor, torch.Tensor], None],
    group: int = 128,
    int8: bool = False,
) -> torch.Tensor:
    # Read before write: `output` may be a view of `input_`'s own slice. The pack reads all of
    # `input_` on this stream before the sum kernel stores into `output`.
    send = pack_rows(input_, group, int8)
    recv = torch.empty_like(send)
    # Equal split of the flattened leading dim == equal split in rows (rows are contiguous).
    all_to_all_fn(recv.view(-1), send.view(-1))
    return unpack_sum_rows(recv, output, world, rank, input_, group, int8)


# ---------------------------------------------------------------------------
# GroupCoordinator-facing entry points (return True when they handled the call)
# ---------------------------------------------------------------------------
def _gate(site: str, rows_floor: int, output: torch.Tensor, input_: torch.Tensor) -> bool:
    cfg = _cfg()
    if site not in cfg["sites"]:
        return False
    try:
        ok = (
            input_.dim() == 2
            and output.dim() == 2
            and input_.dtype in (torch.bfloat16, torch.float16)
            and output.dtype == input_.dtype
            and input_.is_contiguous()
            and output.is_contiguous()
            and input_.shape[-1] == output.shape[-1]
            and input_.shape[-1] % cfg["group"] == 0
            and rows_floor >= max(cfg["min_rows"][site], 1)
        )
    except Exception:
        ok = False
    if ok and not cfg["draft"] and _in_draft():
        ok = False
    if ok and _deterministic_on():
        ok = False
    if not ok:
        _stats[site]["skip"] += 1
    return ok


def _note(site: str, input_: torch.Tensor, output: torch.Tensor, world: int) -> None:
    st = _stats[site]
    st["q"] += 1
    if st["q"] == 1:
        cfg = _cfg()
        hidden = input_.shape[-1]
        logger.info(
            "[%s] %s engaged: in=%s out=%s world=%d fmt=%s row_bytes %d -> %d",
            TAG,
            site,
            tuple(input_.shape),
            tuple(output.shape),
            world,
            cfg["fmt"],
            hidden * input_.element_size(),
            packed_row_bytes(hidden, cfg["group"]),
        )


def _check_due(site: str) -> bool:
    n = _cfg()["check"]
    return (
        n > 0
        and _stats[site]["q"] % n == 1
        and not torch.cuda.is_current_stream_capturing()
    )


def _log_err(site: str, got: torch.Tensor, ref: torch.Tensor) -> None:
    ref32 = ref.float()
    err = (got.float() - ref32).norm() / ref32.norm().clamp_min(1e-30)
    logger.info(
        "[%s] %s check#%d rel_l2=%.4e shape=%s",
        TAG,
        site,
        _stats[site]["q"],
        err.item(),
        tuple(got.shape),
    )


def all_gather_rows(group, output: torch.Tensor, input_: torch.Tensor, site: str) -> bool:
    world = group.world_size
    if world <= 1 or not _gate(site, input_.shape[0], output, input_):
        return False
    if output.shape[0] != world * input_.shape[0]:
        _stats[site]["skip"] += 1
        return False
    cfg = _cfg()
    _note(site, input_, output, world)
    ref = None
    if _check_due(site):
        ref = torch.empty_like(output)
        group.all_gather_into_tensor(ref, input_)
    quant_all_gather(
        output, input_, world, group.all_gather_into_tensor, cfg["group"], cfg["int8"]
    )
    if ref is not None:
        _log_err(site, output, ref)
    return True


def reduce_scatter_rows(group, output: torch.Tensor, input_: torch.Tensor, site: str) -> bool:
    world = group.world_size
    if world <= 1 or not _gate(site, output.shape[0], output, input_):
        return False
    rows = input_.shape[0]
    if rows % world or output.shape[0] != rows // world:
        _stats[site]["skip"] += 1
        return False
    cfg = _cfg()
    _note(site, input_, output, world)
    ref = None
    if _check_due(site):
        ref = torch.empty_like(output)
        group.reduce_scatter_tensor(ref, input_.clone())
    quant_reduce_scatter(
        output,
        input_,
        world,
        group.rank_in_group,
        group.all_to_all_single,
        cfg["group"],
        cfg["int8"],
    )
    if ref is not None:
        _log_err(site, output, ref)
    return True
