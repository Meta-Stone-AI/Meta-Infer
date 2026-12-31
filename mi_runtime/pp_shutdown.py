"""Finish the disaggregated prefill pipeline after the server drains its requests."""


def finish_prefill_shutdown(scheduler, requests, release_rids, send_transfer_work, barrier):
    """Forward ShutdownReq and retire outstanding release messages in wire order.

    Enter after request ingestion, the capacity check and the previous request send.
    Upstream has drained the input queue before dispatching ShutdownReq. No new
    micro-batch or transfer round should be scheduled after it.
    """
    end = "metainfer.pp.shutdown"
    group = scheduler.pp_group
    scheduler._pp_commit_comm_work(send_transfer_work)
    if group.is_last_rank:
        # The last stage normally feeds transfer results back to the first.
        pending = scheduler._pp_send_pyobj_to_next_stage(end, async_send=True)
    else:
        # The next stage can still be waiting for the previous release before
        # it can receive ShutdownReq. An empty verdict is also a message.
        pending = []
        if release_rids is not None:
            pending.extend(scheduler._pp_send_pyobj_to_next_stage(release_rids, async_send=True))
        pending.extend(scheduler._pp_send_reqs_to_next_stage(requests))
        scheduler._pp_send_capacity_digest()

    if group.is_first_rank:
        # The tail may still be waiting for a receive. Waiting on our own
        # sends first could deadlock the ring. Drain until the tail confirms.
        while scheduler._pp_recv_pyobj_from_prev_stage() != end:
            pass
    scheduler._pp_commit_comm_work(pending)
    scheduler._pp_commit_comm_work(scheduler._pp_capacity_send_work)
    barrier(group=scheduler.world_group.cpu_group)
