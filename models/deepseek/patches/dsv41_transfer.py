"""Combine the shared FFN add, existing FP8 quantization and CP8 packet layout.
Each peer gets its original FP8 plane and FP32 scales in one NCCL message.
The receiver accumulates from rank 0 through 7, in the original precision.
This patch is limited to the irregular-CP fast path of this 1214 deployment.
"""

import os, time, json
from pathlib import Path
import torch, triton
import triton.language as tl

MODE = int(os.environ.get("METAINFER_DSV41_TRANSFER", "0"))
assert MODE in (0, 1, 2)
ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
PENDING = []


@triton.jit
def _pack(X, Y, Q, S, G, A: tl.constexpr, NG: tl.constexpr, ROUND_MUL: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.program_id(1)
    g = pid * NG + tl.arange(0, NG)
    valid = g < G
    i = tl.arange(0, 128)
    off = ((r * G + g)[:, None]) * 128 + i[None, :]
    x = tl.load(X + off, valid[:, None], 0.0).to(tl.float32)
    y = tl.load(Y + off, valid[:, None], 0.0).to(tl.float32)
    if ROUND_MUL:
        v = (y + (x * A).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    else:
        v = (y + x * A).to(tl.bfloat16).to(tl.float32)
    z = tl.maximum(tl.max(tl.abs(v), axis=1), 1.0e-10)
    # Use the same float32 reciprocal path as per_token_group_quant.cuh
    # built with the deployment's fast-math compilation flags.
    gain = 448.0 / z
    bits = tl.minimum(v * gain[:, None], 448.0)
    q_base = tl.multiple_of(r * G * 132, 16)
    s_base = tl.multiple_of(r * G * 33 + G * 32, 8)
    tl.store(Q + q_base + g[:, None] * 128 + i[None, :], bits.to(tl.float8e4nv), valid[:, None])
    tl.store(S + s_base + g, z * (1.0 / 448.0), valid)


@triton.jit
def _sum(Q, S, O, G, NG: tl.constexpr):
    g = tl.program_id(0) * NG + tl.arange(0, NG)
    i = tl.arange(0, 128)
    valid = g < G
    off = g[:, None] * 128 + i[None, :]
    acc = tl.zeros((NG, 128), tl.float32)
    for j in tl.static_range(8):
        q = tl.load(Q + tl.multiple_of(j * 132 * G, 16) + off, valid[:, None], 0.0).to(tl.float32)
        s = tl.load(S + tl.multiple_of(j * G * 33 + G * 32, 8) + g, valid, 0.0)
        acc += q * s[:, None]
    tl.store(O + off, acc.to(tl.bfloat16), valid[:, None])


def pack(x, y, alpha, ng=8, warps=4, round_mul=False):
    assert (
        x.shape == y.shape
        and x.dtype == y.dtype == torch.bfloat16
        and x.shape[1] == 5120
        and x.shape[0] % 8 == 0
    )
    assert x.is_contiguous() and y.is_contiguous() and alpha in (1.0, 1.5) and x.is_cuda
    groups = x.shape[0] // 8 * 40
    packet = torch.empty((8, groups * 132), device=x.device, dtype=torch.uint8)
    _pack[(triton.cdiv(groups, ng), 8)](
        x,
        y,
        packet.view(torch.float8_e4m3fn),
        packet.view(torch.float32),
        groups,
        float(alpha),
        ng,
        round_mul,
        num_warps=warps,
    )
    return packet


def planes(packet):
    g = packet.shape[1] // 132
    return packet[:, : 128 * g].view(8, -1, 5120), packet[:, 128 * g :].view(torch.int32).view(8, -1, 40)


def finish(packet, ng=4, warps=4, dst=None):
    g = packet.shape[1] // 132
    assert g % 40 == 0
    if dst is None:
        out = torch.empty((g // 40, 5120), device=packet.device, dtype=torch.bfloat16)
    else:
        assert dst.is_contiguous() and dst.shape == (g // 40, 5120)
        assert dst.device == packet.device and dst.dtype == torch.bfloat16
        out = dst
    _sum[(triton.cdiv(g, ng),)](
        packet.view(torch.float8_e4m3fn), packet.view(torch.float32), out, g, ng, num_warps=warps
    )
    return out


def move(packet, group):
    y = torch.empty_like(packet)
    group.all_to_all_single(y, packet)
    return finish(y)


def attempt(m, layer, route, shared, group):
    from sglang.srt import dsv41_schedule
    from sglang.srt.layers.dsv41_cp_fp8_collectives import _contract, _enabled

    conf = dsv41_schedule.CONFIG["packed"]
    if not conf or shared is None or not _enabled() or not _contract(route, 8) or not _contract(shared, 8):
        return None
    if (
        route.shape != shared.shape
        or group.world_size != 8
        or route.shape[0] % 64
        or not 1024 <= route.shape[0] <= 32768
    ):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    alpha = 1.0 if m.experts.should_fuse_routed_scaling_factor_in_topk else float(m.routed_scaling_factor)
    if alpha not in (1.0, 1.5):
        return None
    packet = pack(route, shared, alpha, round_mul=(conf == 2))
    out = move(packet, group)
    if MODE == 2:
        return out
    assert MODE == 1
    # Compare the pre-wire bytes as well as the end-to-end result.
    from sglang.srt.layers.dsv41_cp_fp8_collectives import _quant

    q, s = _quant(torch.add(shared, route, alpha=alpha))
    qx, sx = planes(packet)
    delta = torch.stack(
        ((qx != q.view(torch.uint8).view_as(qx)).sum(), (sx != s.view(torch.int32).view_as(sx)).sum())
    )
    return out, (layer, route.shape[0], alpha, conf), delta


def check(info, ref):
    out, attrs, delta = info
    assert out.shape == ref.shape and ref.dtype == torch.bfloat16
    bad = (out.view(torch.int16) != ref.view(torch.int16)).sum()
    PENDING.append((attrs, torch.cat((delta, bad.reshape(1)))))


def flush(rank):
    if not PENDING:
        return
    ds = torch.stack([d for _, d in PENDING]).cpu().tolist()
    rows = [[*a, *d] for (a, _), d in zip(PENDING, ds)]
    with (ROOT / f"cp-pack-{rank}.jsonl").open("a") as f:
        print(json.dumps(dict(epoch=time.time(), rows=rows)), file=f)
    PENDING.clear()
