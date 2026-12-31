"""Use a fixed four-way peer-copy gather for the full-size Step5 route payload."""

import logging

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as sm

from .packed_route_ag import gather_packed_routes

_state = {}


def _push(pg, payload):
    if pg not in _state:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Step5 requires eager rendezvous")
        buf = sm.empty(4, 2464, 2352, dtype=torch.uint8, device=payload.device)
        link = sm.rendezvous(buf, pg)
        view = [link.get_buffer(i, buf.shape, torch.uint8) for i in range(4)]
        _state[pg] = buf, link, view, dist.get_rank(pg)
    buf, link, peers, rank = _state[pg]
    # No peer may write until all readers have consumed the previous packed array.
    link.barrier(channel=0)
    for offset in (1, 2, 3):
        peers[(rank + offset) % 4][rank].copy_(payload, non_blocking=True)
    buf[rank].copy_(payload, non_blocking=True)
    link.barrier(channel=0)
    return buf.view(9856, 2352)


def gather_full_routes(group, recv, send):
    if (
        group.world_size == 4
        and send.shape == (2464, 2352)
        and send.dtype == torch.uint8
        and send.is_contiguous()
        and send.is_cuda
        and recv.shape == (9856, 2352)
    ):
        pg = group.device_group
        fresh = pg not in _state
        graph = torch.cuda.is_current_stream_capturing()
        if fresh or graph:
            packed = _push(pg, send)
            if graph:
                return packed
        gather_packed_routes(group, recv, send)
        if fresh:
            if not torch.equal(recv, packed):
                raise RuntimeError("Step5 four-card gather payload mismatch")
            logging.getLogger(__name__).info("Step5 verified AG exact rank=%d", dist.get_rank(pg))
    else:
        gather_packed_routes(group, recv, send)
    return recv
