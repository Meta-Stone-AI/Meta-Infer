"""DCP4 INT8 unicast MPI-like GPU IPC reduction. All ranks call init before capture on a single host."""

import torch
import torch.distributed as dist
from pathlib import Path
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary


@cache_once
def module():
    return load_jit(
        "metainfer_glm54_dcp_int8_reduce",
        cuda_files=[str(Path(__file__).resolve().with_suffix(".cuh"))],
        cuda_wrappers=[("run", "dcp_peer_reduce<0>"), ("quick", "dcp_peer_reduce<1>")],
    )


class Peer:
    def __init__(self, g):
        self.rank = dist.get_rank(g)
        assert dist.get_world_size(g) == 4 and not torch.cuda.is_current_stream_capturing()
        assert torch.cuda.get_device_capability() == (12, 0)
        lib = self.lib = CudaRTLibrary()
        cap = 5 * 1024 * 1024
        p = self.local = lib.cudaMalloc(cap)
        lib.cudaMemset(p, 0, cap)
        torch.cuda.synchronize()
        handles = [None] * 4
        dist.all_gather_object(handles, lib.cudaIpcGetMemHandle(p), group=g)
        self.alloc = [
            p.value if j == self.rank else lib.cudaIpcOpenMemHandle(h).value for j, h in enumerate(handles)
        ]
        self.peers = torch.tensor(self.alloc, dtype=torch.int64, device="cuda")
        self.mod = module()
        torch.cuda.synchronize()
        dist.barrier(group=g)

    def run(self, v, lse, base_e=True, quick=False, w=0):
        b = v.size(0)
        assert v.data_ptr() % 16 == 0
        y = v.new_empty((b, 8, 256))
        if not w:
            w = 1 if b <= 16 else 8
        fn = self.mod.quick if quick else self.mod.run
        fn(v, lse, self.peers, y, self.rank, base_e, w)
        return y
