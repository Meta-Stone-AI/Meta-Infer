"""Hierarchical BF16 collectives for the two-node GLM-5.3 decode TP group."""

import logging
import os
import socket

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)
_MAX_ROWS = int(os.environ.get("METAINFER_GLM53_DECODE_HIERARCHY_MAX_ROWS", "0"))
_groups = None


class HierarchicalCollectives:
    def __init__(self, target, intra, pair):
        self.target = target
        self.intra = intra
        self.pair = pair
        self.rank_order = torch.tensor(
            [2 * i for i in range(8)] + [2 * i + 1 for i in range(8)],
            device=target.device,
        )
        self.pair_order = torch.argsort(self.rank_order)
        self.observed = set()

    def valid(self, group, small, full):
        return (
            group is self.target
            and small.ndim == full.ndim == 2
            and small.is_cuda and full.is_cuda
            and small.is_contiguous() and full.is_contiguous()
            and small.dtype == full.dtype == torch.bfloat16
            and 0 < small.shape[0] <= _MAX_ROWS
            and small.shape[1] == full.shape[1] == 6144
            and full.shape[0] == 16 * small.shape[0]
        )

    def log_shape(self, op, rows):
        key = (op, rows)
        if key not in self.observed:
            self.observed.add(key)
            logger.info("PD D hierarchical %s engaged rows=%d rank=%d", op, rows, self.target.rank_in_group)

    def all_gather(self, group, output, input_):
        if not self.valid(group, input_, output):
            return False
        rows, hidden = input_.shape
        self.log_shape("AllGather", rows)
        remote_pair = input_.new_empty((2 * rows, hidden))
        striped = torch.empty_like(output)
        with self.pair.change_state(enable=True), self.intra.change_state(enable=True):
            self.pair.all_gather(remote_pair, input_)
            self.intra.all_gather(striped, remote_pair)
        torch.index_select(striped.view(16, rows, hidden), 0, self.rank_order,
                           out=output.view(16, rows, hidden))
        return True

    def reduce_scatter(self, group, output, input_):
        if not self.valid(group, output, input_):
            return False
        rows, hidden = output.shape
        self.log_shape("ReduceScatter", rows)
        # The caller may use the local slice of input as output. Complete the
        # reorder before writing that slice, on the same stream as both NCCL ops.
        packed = torch.empty_like(input_)
        torch.index_select(input_.view(16, rows, hidden), 0, self.pair_order,
                           out=packed.view(16, rows, hidden))
        reduced_pair = output.new_empty((2 * rows, hidden))
        with self.pair.change_state(enable=True), self.intra.change_state(enable=True):
            self.intra.reduce_scatter(reduced_pair, packed)
            self.pair.reduce_scatter(output, reduced_pair)
        return True


def initialize(target, local_rank, backend, create_group):
    if not _MAX_ROWS:
        return
    if envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get():
        raise ValueError("D hierarchical collectives change BF16 reduction order")
    assert backend == "nccl" and 1 <= _MAX_ROWS <= 4
    assert target.ranks == list(range(16)) and dist.get_world_size() == 16
    global _groups
    assert _groups is None
    hosts = [None] * 16
    dist.all_gather_object(hosts, socket.gethostname(), group=target.cpu_group)
    assert hosts[:8] == [hosts[0]] * 8 and hosts[8:] == [hosts[8]] * 8 and hosts[0] != hosts[8]
    kwargs = dict(local_rank=local_rank, backend=backend, use_pynccl=True,
                  use_custom_allreduce=False, use_mscclpp=False,
                  use_torch_symm_mem_allreduce=False)
    intra = create_group([list(range(8)), list(range(8, 16))], group_name="d_hierarchy_intra", **kwargs)
    pair = create_group([[rank, rank + 8] for rank in range(8)], group_name="d_hierarchy_pair", **kwargs)
    assert intra.pynccl_comm and intra.pynccl_comm.available
    assert pair.pynccl_comm and pair.pynccl_comm.available
    _groups = (intra, pair, HierarchicalCollectives(target, intra.pynccl_comm, pair.pynccl_comm))


def destroy():
    global _groups
    if _groups is not None:
        intra, pair, _ = _groups
        _groups = None
        pair.destroy()
        intra.destroy()


def try_all_gather(group, output, input_):
    return _groups is not None and _groups[2].all_gather(group, output, input_)


def try_reduce_scatter(group, output, input_):
    return _groups is not None and _groups[2].reduce_scatter(group, output, input_)
