"""Isolated 1214 linear path. Pinned MXFP8 with per-row 32-wide scales.

Mode 1 executes both paths and always returns the reference. Device counters
remain valid across graph replays. Mode 2 uses the qualified shape table.
No change to BF16 inputs, swizzling, quantization, K-split or output type.
"""

from pathlib import Path
import os, json, time
import torch, triton
import triton.language as tl

MODE = int(os.environ.get("METAINFER_DSV41_DENSE", "0"))
assert MODE in (0, 1, 2)
RAW = None
BUFS = {}
KEYS = {}
STATS = None
ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
# Key is the actual (output channels, reduction width). The installed
# table and its qualification log are content-addressed in the image.
TABLE = {
    (1792, 5120): [(6, 24, 1), (160, 160, 1), (224, 224, 1), (288, 288, 1), (4096, 4096, 2)],
    (4096, 1280): [(6, 24, 1), (40, 48, 1), (72, 80, 1), (96, 96, 3), (144, 160, 1), (288, 288, 1)],
    (5120, 288): [
        (6, 24, 1),
        (40, 48, 1),
        (72, 96, 1),
        (120, 120, 2),
        (144, 160, 3),
        (192, 192, 3),
        (240, 240, 4),
        (288, 288, 4),
        (384, 384, 4),
        (768, 768, 4),
        (12288, 12288, 5),
        (24576, 24576, 2),
        (32768, 32768, 3),
    ],
    (5120, 1024): [
        (6, 24, 1),
        (40, 48, 1),
        (72, 96, 1),
        (120, 120, 3),
        (144, 160, 3),
        (192, 192, 3),
        (240, 240, 5),
    ],
    (5120, 8192): [(16, 32, 1), (64, 64, 1), (96, 96, 1), (128, 128, 2), (192, 192, 1)],
    (32768, 1280): [
        (16, 32, 1),
        (64, 64, 3),
        (96, 96, 1),
        (128, 128, 5),
        (192, 192, 1),
        (384, 384, 2),
        (768, 768, 5),
        (1024, 1024, 5),
        (1536, 1536, 5),
        (2048, 2048, 5),
        (4096, 4096, 2),
    ],
}
FAST = int(os.environ.get("METAINFER_DSV41_DENSE_TILES", "0"))
assert FAST in (0, 1)


@triton.jit
def _compare(A, B, S, N, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    offs = i * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(A + offs, offs < N, 0)
    y = tl.load(B + offs, offs < N, 0)
    diff = tl.sum((x != y).to(tl.int32), axis=0)
    if diff != 0:
        tl.atomic_add(S + 1, diff.to(tl.int64))
    if i == 0:
        tl.atomic_add(S, tl.full((), 1, tl.int64))


def check(ref, x, tactic, k):
    global STATS
    if STATS is None:
        assert not torch.cuda.is_current_stream_capturing()
        STATS = torch.zeros((8192, 2), device=x.device, dtype=torch.int64)
    assert x.shape == ref.shape and x.dtype == ref.dtype == torch.bfloat16
    assert ref.is_contiguous() and x.is_contiguous()
    m, n = x.shape
    shape = (m, n, k, tactic, int(torch.cuda.is_current_stream_capturing()))
    i = KEYS.setdefault(shape, len(KEYS))
    assert i < STATS.shape[0]
    _compare[(triton.cdiv(x.numel(), 4096),)](
        ref.view(torch.int16), x.view(torch.int16), STATS[i], x.numel(), 4096
    )


def flush(rank):
    if STATS is None:
        return
    torch.cuda.synchronize()
    dump = STATS[: len(KEYS)].cpu().tolist()
    records = [(*shape, *dump[i]) for shape, i in KEYS.items() if dump[i][0]]
    if not records:
        return
    with (ROOT / f"dense-{rank}.jsonl").open("a") as f:
        print(json.dumps(dict(epoch=time.time(), mode=MODE, fast=FAST, rows=records)), file=f)
    STATS.zero_()
    torch.cuda.synchronize()


def initialize(x):
    global RAW
    from flashinfer.gemm.gemm_base import _load_gemm_sm120_mxfp8_module, DEFAULT_WORKSPACE_SIZE

    assert torch.cuda.get_device_capability(x.device) == (12, 0)
    raw = _load_gemm_sm120_mxfp8_module()
    # v1 exposes three SM120 tile shapes with two operand orders each.
    # The policy only selects tactics 0 through 5.
    if raw.mxfp8_gemm_tactic_num() not in (6, 10):
        RAW = False
        return
    RAW = (raw.mxfp8_gemm, DEFAULT_WORKSPACE_SIZE)


def select(m, n, k):
    if FAST:
        for lo, hi, tac in TABLE.get((n, k), ()):
            if lo <= m <= hi:
                return tac
    return 0


def run(x, w, sx, sw):
    if (
        x.ndim != 2
        or w.ndim != 2
        or x.shape[0] < 1
        or x.dtype != torch.float8_e4m3fn
        or w.dtype != x.dtype
        or x.shape[1] != w.shape[1]
        or not x.is_cuda
        or sx.ndim not in (1, 2)
        or sw.ndim not in (1, 2)
        or sw.dtype != torch.uint8
        or sx.dtype != torch.uint8
        or not x.is_contiguous()
        or not w.is_contiguous()
        or not sx.is_contiguous()
        or not sw.is_contiguous()
    ):
        return None
    m, k = x.shape
    n = w.shape[0]
    if n < 128 or k < 128 or n % 32 or k % 32:
        return None
    if sx.numel() != ((m + 127) // 128 * 128) * ((k + 127) // 128 * 4) or sw.numel() != (
        (n + 127) // 128 * 128
    ) * ((k + 127) // 128 * 4):
        return None
    if sx.ndim > 1:
        sx = sx.view(-1)
    if sw.ndim > 1:
        sw = sw.t().contiguous().view(-1)
    if RAW is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        initialize(x)
    if RAW is False:
        return None
    mm, size = RAW
    sid = torch.cuda.current_stream().cuda_stream
    if sid not in BUFS:
        # Allocate only outside capture. A newly selected stream without
        # an eager warm-up remains on the engine's ordinary implementation.
        if torch.cuda.is_current_stream_capturing():
            return None
        BUFS[sid] = torch.empty(size, device=x.device, dtype=torch.uint8)
    tactic = select(m, n, k)
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    mm(x, w, sx, sw, out, BUFS[sid], tactic)
    return out, tactic
