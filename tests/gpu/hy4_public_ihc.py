"""Exercise the public CUDA build and Triton implementation on HY4 dimensions."""

import torch
from sglang.kernels.ops.layernorm import hy4_ihc as ihc
from sglang.srt.managers.schedule_policy import SchedulePolicy
from types import SimpleNamespace

policy = SchedulePolicy(
    "uniboost", None, False, False, False, uniboost_gamma=10.0, uniboost_rank_invariant=True
)
req = SimpleNamespace(arrival_processed_tokens=17)
assert policy._uniboost_phi(req, 10) < policy._uniboost_phi(req, 2000)
print("PASS: UniBoost rank-invariant gamma=10")
torch.manual_seed(42)
for n in [16, 896]:
    x = torch.randn(n, 4, 6144, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(8, 24576, device="cuda") / 156.77
    args = (x, w, torch.ones(2, device="cuda"), torch.zeros(8, device="cuda"), 2.0, 1e-6, 1e-6)
    with ihc.hy4_ihc_forward_mode(False):
        assert ihc._selected_hpc_ihc_op("fuse_ihc_pre", 4, 6144, n) is not None
        cuda = ihc.fused_hy4_ihc_pre(*args)
    with ihc.hy4_ihc_forward_mode(True):
        assert ihc._selected_hpc_ihc_op("fuse_ihc_pre", 4, 6144, n) is None
        triton = ihc.fused_hy4_ihc_pre(*args)
    for name, a, b in zip(["output", "post"], cuda, triton):
        assert a.shape == b.shape and a.dtype == b.dtype
        diff = (a.float() - b.float()).abs()
        relative_l2 = diff.norm() / b.float().norm()
        print(n, name, "relative L2", relative_l2.item(), "max abs", diff.max().item())
        assert relative_l2 < (0.005 if name == "output" else 0.0001)
