"""Four-rank bit-preserving gather for the packed Step5 prefill router payload."""
import logging

import torch

_workspace_by_group = {}
_log = logging.getLogger(__name__)


def gather_packed_routes(group, recv, send):
    rows, row_bytes = send.shape
    # Both pipeline stages use consecutive, same-switch TP4 ranks on one host.
    if (
        group.world_size != 4
        or (row_bytes != 2368 and (row_bytes != 2352 or rows != 2464))
        or rows > 3072
        or send.dtype != torch.uint8
        or not send.is_contiguous()
        or torch.cuda.get_device_capability(send.device) != (12, 0)
    ):
        group.all_gather_into_tensor(recv, send)
        return
    process_group = group.device_group
    state = _workspace_by_group.get(process_group)
    if state is None:
        from flashinfer.comm.pcie_ipc_collectives.all_gather import PcieIpcAllGatherWorkspace
        work = PcieIpcAllGatherWorkspace(process_group, max_numel=3072 * 1184, dtype=torch.bfloat16)
        state = dict(work=work, stream=None, event=torch.cuda.Event(), reported=False)
        _workspace_by_group[process_group] = state
    work = state["work"]
    wire = send.view(torch.bfloat16)
    if not work.supports(wire):
        group.all_gather_into_tensor(recv, send)
        return
    stream = torch.cuda.current_stream(send.device)
    if state["stream"] is not None and state["stream"] != stream:
        state["event"].record(state["stream"])
        stream.wait_event(state["event"])
        work.rebind_stream()
    cfg = None
    if send.device.index < 4 and rows == 2464:
        from dataclasses import replace

        cfg = replace(work.launch_config(wire), blocks=min(32, work.max_blocks), threads=256)
        if not state["reported"]:
            _log.info("Step5 PP0 AG %s", cfg)
    work.all_gather(wire, out=recv.view(torch.bfloat16), config=cfg)
    state["stream"] = stream
    if not state["reported"]:
        _log.info("Step5 four-rank packed IPC all-gather active, local shape %s", tuple(wire.shape))
        state["reported"] = True

