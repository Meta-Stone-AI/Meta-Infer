"""Per-layer graphs for local expert math only. CP collectives stay outside."""

import os
from collections import Counter
from copy import copy
import json
from pathlib import Path
from threading import local

ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")
state = local()


def eligible(cp, batch_size, lengths, local_lengths, padding, parallel):
    return (
        cp
        and batch_size == 1
        and tuple(lengths) == (128,)
        and tuple(local_lengths) == (16,)
        and padding == 0
        and (
            parallel.tp_size,
            parallel.attn_cp_size,
            parallel.attn_tp_size,
            parallel.attn_dp_size,
            parallel.moe_ep_size,
        )
        == (8, 8, 1, 1, 4)
    )


def write(payload):
    with (ROOT / f"tail-rank{state.rank}.jsonl").open("a") as f:
        print(json.dumps(payload, allow_nan=False), file=f)


def eligible_group(cp, batch_size, lengths, local_lengths, padding, parallel):
    # Each request must be a complete SWA window. Partial tails / uneven
    # partitions, different TP layout and padded rows retain eager execution.
    return (
        2 <= batch_size <= int(os.environ.get("METAINFER_DSV41_TAIL_MAX_BS", "1"))
        and batch_size <= 16
        and tuple(lengths) == (128,) * batch_size
        and tuple(local_lengths) == (16,) * batch_size
        and eligible(cp, 1, (128,), (16,), padding, parallel)
    )


def begin(tail, batch, cp, parallel, sites=1):
    import torch

    state.active = False
    args = (cp, batch.batch_size, tail.extend_seq_lens_cpu, tail.local_lens_cpu, tail.pad_rows, parallel)
    if tail.cp_metadata is None or not (eligible(*args) or eligible_group(*args)):
        return
    state.bs = batch.batch_size
    if torch.cuda.is_current_stream_capturing():
        return
    state.rank = parallel.attn_cp_rank
    state.expected = sites * 19
    if not hasattr(state, "entries"):
        state.entries = {}
        state.pool = torch.cuda.graph_pool_handle()
        state.stream = torch.cuda.current_stream().cuda_stream
    if torch.cuda.current_stream().cuda_stream != state.stream:
        return
    state.mode = mode = "on"
    state.counts = Counter()
    state.active = True
    state.clock = None
    if mode.startswith("time-"):
        state.clock = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        state.clock[0].record()


def finish():
    if not getattr(state, "active", False):
        return
    state.active = False
    report = dict(mode=state.mode, bs=state.bs, counts=dict(state.counts))
    if state.clock is not None:
        start, end = state.clock
        end.record()
        end.synchronize()
        report["ms"] = start.elapsed_time(end)
    if state.mode != "on" or state.rank == 0 or state.counts["replay"] != state.expected:
        write(report)


def signature(tensors):
    return tuple(None if x is None else (tuple(x.shape), x.dtype, x.device) for x in tensors)


def duplicate(x):
    return None if x is None else x.detach().contiguous().clone()


class Entry:
    def __init__(self, inputs):
        self.key = signature(inputs)
        self.values = tuple(duplicate(x) for x in inputs)
        self.warm = 0
        self.checked = 0
        self.graph = None

    def capture(self, compute):
        import torch

        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(pool=state.pool, capture_error_mode="thread_local")
        try:
            result = compute(*self.values)
        finally:
            graph.capture_end()
        self.graph = graph
        self.output = result

    def replay(self, inputs):
        for dst, src in zip(self.values, inputs, strict=True):
            if dst is not None:
                dst.copy_(src)
        self.graph.replay()
        return self.output


def forward(mlp, x, batch, *, input_ids, input_ids_global, skip_shared_experts, return_moe_output):
    def eager():
        return mlp(
            x,
            batch,
            input_ids=input_ids,
            input_ids_global=input_ids_global,
            skip_shared_experts=skip_shared_experts,
            return_moe_output=return_moe_output,
            leave_output_sum=True,
        )

    if not getattr(state, "active", False):
        return eager()
    import torch

    layer = mlp.layer_id
    if (
        state.mode == "time-off"
        or layer not in range(21, 40)
        or return_moe_output
        or skip_shared_experts
        or mlp._enable_a2a_moe
        or mlp._fuse_shared_experts_inside_sbo
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.shape != (state.bs * 128, 5120)
        or input_ids is None
        or input_ids.numel() != state.bs * 16
        or input_ids_global is None
        or input_ids_global.numel() != state.bs * 128
    ):
        state.counts["eager"] += 1
        return eager()
    inputs = (x, input_ids, input_ids_global, batch.num_token_non_padded)

    def compute(values, ids, global_ids, non_padded):
        static = copy(batch)
        static.num_token_non_padded = non_padded
        output = mlp(
            values,
            static,
            input_ids=ids,
            input_ids_global=global_ids,
            skip_shared_experts=False,
            return_moe_output=False,
            leave_output_sum=True,
        )

        return output.get_merged() if hasattr(output, "get_merged") else output

    def merged():
        output = eager()
        return output.get_merged() if hasattr(output, "get_merged") else output

    return execute(layer, "mlp", inputs, compute, merged)


def project(attn, site, x):
    op = getattr(attn, site)
    if not getattr(state, "active", False):
        return op(x)
    import torch

    if (
        state.mode in ("time-off", "time-mlp")
        or not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.ndim != 2
        or x.shape[0] != state.bs * 16
        or x.dtype != torch.bfloat16
        or attn.layer_id not in range(21, 40)
        or attn.attn_tp_size != 1
    ):
        state.counts["eager"] += 1
        return op(x)

    def compute(value):
        out, bias = op(value)
        if bias is not None:
            raise RuntimeError("unexpected projection bias")
        return out

    return execute(attn.layer_id, site, (x,), compute, lambda: compute(x)), None


def execute(layer, site, inputs, compute, eager):
    import torch

    key = (state.bs, layer, site)
    entry = state.entries.get(key)
    if entry is None:
        entry = state.entries[key] = Entry(inputs)
    if entry.key != signature(inputs):
        state.counts["shape_miss"] += 1
        return eager()
    if entry.warm < 2:
        entry.warm += 1
        state.counts["warm"] += 1
        return eager()
    if entry.graph is None:
        entry.capture(compute)
    y = entry.replay(inputs)
    if entry.checked < 2 or state.mode == "check":
        reference = eager()
        match = torch.equal(reference, y)
        write(dict(layer=layer, site=site, match=match, check=entry.checked, bs=state.bs))
        if not match:
            raise RuntimeError(f"tail {site} result mismatch at layer {layer}")
        entry.checked += 1
        state.counts["check"] += 1
    state.counts["replay"] += 1
    return y
