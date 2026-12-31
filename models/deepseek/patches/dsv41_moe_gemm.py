"""Check the two SM120 swapped A/B MoE profiles against tuned SGLang.

Only applies to eager execution of substantial MXFP4 x MXFP8 batches.
During comparison the engine always consumes the unmodified output.
Device timings stay off the inference path for modes 0 and 2.
"""

import os, json, time
from pathlib import Path
import torch

BASE = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
MODE = int(os.environ.get("METAINFER_DSV41_MOEGEMM", "0"))
assert MODE in (0, 1)
PENDING = []
SEQUENCE = {}
# Qualification is done per actual row count using the deployed model.
# install table maps M -> pair of FlashInfer tactics for FC1 / FC2.
TABLE = {}
PROFILES = ((16, 36), (16, 38))


def launch(fn, **a):
    from sglang.srt import dsv41_schedule

    t = dsv41_schedule.CONFIG["mtile"]
    x = a["input"]
    m = x.shape[0]
    if not t or m < 512 or m > 32768 or torch.cuda.is_current_stream_capturing():
        fn(**a)
        return
    if (
        x.dtype != torch.float8_e4m3fn
        or x.shape != (m, 5120)
        or a["fc1_expert_weights"].shape != (96, 2304, 320)
        or a["fc2_expert_weights"].shape != (96, 5120, 72)
        or a["token_selected_experts"].shape != (m, 6)
        or a["output_dtype"] != torch.bfloat16
        or a["tp_size"] != 2
        or a["ep_size"] != 4
        or a["use_fused_finalize"]
        or not a["use_mxfp8_act_scaling"]
        or a["use_w4_group_scaling"]
        or a["swiglu_alpha"] is not None
        or a["swiglu_beta"] is not None
        or a["fc1_expert_biases"] is not None
        or a["fc2_expert_biases"] is not None
    ):
        fn(**a)
        return
    if MODE == 2:
        profile = TABLE.get(m)
        if profile is not None:
            a["profile_ids"] = list(profile)
        fn(**a)
        return
    assert MODE == 1
    out = a["output"]
    b = torch.empty_like(out)
    # Rotate per layer and M, even when log entries were just drained.
    # Rotating on the shared pending length ties every other layer to
    # one of the two profiles on a fixed sequence of shapes.
    key = (m, a["fc1_expert_weights"].data_ptr())
    turn = SEQUENCE.get(key, 0)
    SEQUENCE[key] = turn + 1
    # Keep the experimental result only long enough to check every bit.
    # Rotate candidate and order. Compare the *actual* FI autotuned path.
    i = turn % 2
    args = dict(a, output=b, profile_ids=list(PROFILES[i]))
    start, pivot, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    order = (turn // 2) % 2
    b.fill_(float("nan"))
    start.record()
    fn(**(args if order else a))
    pivot.record()
    fn(**(a if order else args))
    end.record()
    diff = (out.view(torch.int16) != b.view(torch.int16)).sum()
    PENDING.append((m, i, order, start, pivot, end, diff))


def flush(rank):
    if not PENDING:
        return
    torch.cuda.synchronize()
    compare = torch.stack([r[6] for r in PENDING]).cpu().tolist()
    rows = []
    for (m, i, order, a, b, c, _), bad in zip(PENDING, compare):
        ref, alt = (a.elapsed_time(b), b.elapsed_time(c))
        if order:
            ref, alt = alt, ref
        rows.append([m, *PROFILES[i], order, bad, round(ref, 6), round(alt, 6)])
    with (BASE / f"moegemm-{rank}.jsonl").open("a") as f:
        print(json.dumps(dict(epoch=time.time(), rows=rows)), file=f)
    PENDING.clear()
