"""Shape-specific PCIe TP8 launch policy, locked to the observed FI contract.

Use only after startup tuning and group consensus. A different topology, math
tree, expected tactic or shape always keeps the original implementation.
"""

import torch
import torch.distributed as dist
import time, os, json
from pathlib import Path

MODE = int(os.environ.get("METAINFER_DSV41_REDUCE", "0"))
assert MODE in (0, 1, 2)
TABLE = {
    64: ((0, 96, 512), ("group", 4, 32, 64)),
    66: ((0, 96, 512), ("group", 4, 32, 64)),
    72: ((0, 96, 512), ("group", 4, 32, 64)),
    80: ((0, 96, 512), ("group", 4, 13, 512)),
    84: ((0, 96, 512), ("group", 3, 32, 64)),
    96: ((0, 96, 512), ("group", 3, 32, 64)),
    108: ((0, 96, 512), ("group", 3, 17, 512)),
    120: ((0, 96, 512), ("group", 4, 32, 256)),
    128: ((0, 96, 1024), ("group", 4, 32, 256)),
    144: ((0, 96, 1024), ("group", 4, 32, 256)),
    168: ((0, 96, 1024), ("group", 4, 32, 256)),
    192: ((0, 96, 1024), ("group", 3, 32, 256)),
    240: ((0, 96, 1024), ("group", 3, 32, 256)),
    3072: ((2, 64, 512), ("fi", 128, 1024)),
}
STATS = []
ROOT = Path("/tmp/mi-single/dsv41-flash/standalone/diagnostics")


def report(rank, **kw):
    with (ROOT / f"reduce-{rank}.jsonl").open("a") as f:
        print(json.dumps(dict(epoch=time.time(), mode=MODE, **kw)), file=f)


def flush(rank):
    if not STATS:
        return
    for rank0, rows, counters in STATS:
        z = counters.cpu().tolist()
        if any(r[0] for r in z):
            report(rank0, op="check", by_size=[[m, *r] for m, r in zip(rows, z) if r[0]])
            counters.zero_()


class Policy:
    def __init__(self, parent, table):
        from flashinfer.comm.pcie_ipc_policy import IpcLaunchConfig, IpcVariant, _is_launchable

        self.ws = parent._workspace
        self.rank = dist.get_rank(parent._group)
        self.grouped = None
        self.options = {}
        status = []
        opts = {}
        for m, (historical, method) in sorted(table.items()):
            old = self.ws._tuned.get((m * 5120, 5120, torch.bfloat16))
            if old is None:
                continue
            actual = (int(old.variant), int(old.blocks), int(old.threads))
            status.append((m, actual))
            if tuple(historical) != actual:
                continue
            if method[0] == "group":
                assert (actual[0] == 0 and 64 <= m < 256 and method[1] in range(5)) or (
                    actual[0] == 3 and m < 64 and method[1] in range(5, 9)
                )
                opts[m] = tuple(method[1:])
            else:
                assert method[0] == "fi"
                c = IpcLaunchConfig(*method[1:], IpcVariant(actual[0]))
                assert _is_launchable(8, c, 128)
                opts[m] = c
        if self.ws.profile != "pcieswitch-pairs":
            opts = {}
        if any(table[m][1][0] == "group" for m in opts):
            import flashinfer
            import hashlib
            from sglang.srt.dsv41_group_all_reduce import HEADER_HASH

            header = (
                Path(flashinfer.__file__).resolve().parent
                / "data/include/flashinfer/comm/pcie_ipc_all_reduce.cuh"
            )
            if not header.is_file() or hashlib.sha256(header.read_bytes()).hexdigest() != HEADER_HASH:
                opts = {m: c for m, c in opts.items() if table[m][1][0] != "group"}
        verdict = (self.ws.profile, status, sorted(opts), table)
        choices = [None] * 8
        dist.all_gather_object(
            choices, verdict, group=parent._cpu_group if parent._cpu_group is not None else parent._group
        )
        if not all(v == verdict for v in choices):
            opts = {}
        if any(table[m][1][0] == "group" for m in opts):
            from sglang.srt.dsv41_group_all_reduce import Workspace

            self.grouped = Workspace(parent._group)
        for i, (m, c) in enumerate(sorted(opts.items())):
            self.options[m] = (i, table[m][1][0], c)
        if MODE == 1 and opts:
            self.counters = torch.zeros((len(opts), 2), device=parent._device, dtype=torch.int64)
            STATS.append((self.rank, sorted(opts), self.counters))
        report(self.rank, op="attach", tactics=status, active=sorted(opts), profile=self.ws.profile)

    def reduce(self, x, stream):
        if x.ndim != 2 or x.shape[1] != 5120 or x.shape[0] not in self.options or x.dtype != torch.bfloat16:
            return self.ws.all_reduce(x)
        from flashinfer.autotuner import AutoTuner

        if AutoTuner.get().is_tuning_mode:
            return self.ws.all_reduce(x)
        i, mode, cfg = self.options[x.shape[0]]
        if mode == "fi":
            alt = self.ws.all_reduce(x, config=cfg)
        else:
            # The parent permits stream changes across phase transitions
            # only. Share the same order and graph-capture contract.
            self.grouped.stream = stream.cuda_stream
            alt = self.grouped.reduce(x, torch.empty_like(x), *cfg)
        if MODE == 2:
            return alt
        ref = self.ws.all_reduce(x)
        self.counters[i, 0].add_(1)
        self.counters[i, 1].add_((ref.view(torch.int16) != alt.view(torch.int16)).sum())
        return ref

    def close(self):
        if self.grouped is not None:
            self.grouped.close()


def setup(parent, hidden):
    if MODE and TABLE and parent._world_size == 8 and parent.max_numel == 8192 * 5120 and hidden == 5120:
        return Policy(parent, TABLE)
    return None
