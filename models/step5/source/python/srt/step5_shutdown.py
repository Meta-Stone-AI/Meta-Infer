"""Step5 shutdown for multi-worker HTTP prefill and CUDA graph decode."""

import asyncio
import logging
import os
import shutil
import signal
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)


def directory(ports):
    if os.getenv("METAINFER_MODEL") != "step5" or os.getenv("METAINFER_ROLE") != "prefill":
        return None
    from sglang.srt.runtime_context import get_disagg, get_parallel, get_serving

    cfg, parallel = get_serving(), get_parallel()
    if (
        get_disagg().disaggregation_mode == "prefill"
        and cfg.tokenizer_worker_num == 4
        and cfg.detokenizer_worker_num == 1
        and not cfg.skip_tokenizer_init
        and not cfg.enable_http2
        and not cfg.enable_http_worker_reuseport
        and parallel.nnodes == parallel.dp_size == parallel.attn_dp_size == 1
        and parallel.pp_size == 2
        and parallel.tp_size == 4
    ):
        if not ports.instance_id or not ports.instance_id.isalnum():
            raise ValueError("Step5 requires a unique instance ID")
        return Path(tempfile.gettempdir()) / f"step5-drain-{ports.instance_id}"
    return None


async def confirm_worker(worker):
    from sglang.srt.environ import envs

    deadline = time.monotonic() + 15
    while worker.rid_to_state:
        if time.monotonic() >= deadline:
            raise TimeoutError("Step5 HTTP requests still active")
        await asyncio.sleep(0.1)
    if worker.server_status.name != "Up" or envs.SGLANG_FORCE_SHUTDOWN.get():
        raise RuntimeError("Step5 worker not ready or forced down")
    (worker._step5_drain / str(os.getpid())).touch(exist_ok=False)
    logger.info("Step5 worker drained pid=%d", os.getpid())


def _join(label, processes, seconds, valid=(0,)):
    deadline = time.monotonic() + seconds
    for proc in processes:
        proc.join(timeout=max(0, deadline - time.monotonic()))
    codes = {proc.pid: proc.exitcode for proc in processes}
    if len(codes) != len(processes) or any(code not in valid for code in codes.values()):
        raise RuntimeError(f"Step5 {label} incomplete or abnormal: {codes}")
    logger.info("Step5 %s joined %s", label, codes)


def join_workers(router, children):
    workers = [child.process for child in children]
    if len(workers) != 4:
        raise RuntimeError("Step5 HTTP worker count changed")
    # Uvicorn can re-raise SIGTERM after a successful lifespan shutdown.
    _join("HTTP workers", workers, 20, (0, -signal.SIGTERM))
    missing = [p.pid for p in workers if not (router._step5_drain / str(p.pid)).is_file()]
    if missing:
        raise RuntimeError(f"Step5 missing worker drain acknowledgements: {missing}")
    router._step5_joined = True


def _on_router(router, action):
    loop = router._loop
    if threading.current_thread() is router._thread or not loop.is_running():
        raise RuntimeError("Step5 router event loop unavailable")
    pending = asyncio.run_coroutine_threadsafe(action(router), loop)
    try:
        pending.result(timeout=3)
    except BaseException:
        pending.cancel()
        raise


async def _stop_forwarding(router):
    # Both handles are concurrent.futures.Future objects. Cancelling a handle
    # alone does not wait for the underlying asyncio task to finish unwinding.
    handles = (router._task, router._handle_task)
    tasks = asyncio.all_tasks() - {asyncio.current_task()}
    if len(tasks) != 2 or any(f.done() for f in handles):
        raise RuntimeError("Unexpected Step5 router tasks")
    for handle in handles:
        handle.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    if not all(task.cancelled() for task in tasks):
        raise RuntimeError("Step5 router forwarding did not stop cleanly")
    router._step5_quiesced = True


async def _dispatch(router):
    from sglang.srt.managers.io_struct import ShutdownReq, async_sock_send

    await _stop_forwarding(router)
    await async_sock_send(router.send_to_scheduler, ShutdownReq())


async def _close_sockets(router):
    if not getattr(router, "_step5_quiesced", False):
        await _stop_forwarding(router)
    reader = router.load_snapshot_reader
    if reader is not None:
        router._loop.remove_reader(reader.fileno())
        reader.close()
    router.socket_mapping.clear_all_sockets()
    router.receive_from_worker.close(linger=0)
    router.recv_from_detokenizer.close(linger=0)
    router.send_to_scheduler.close(linger=0)


def _close_router(router):
    try:
        _on_router(router, _close_sockets)
    finally:
        loop = router._loop
        if loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        router._thread.join(timeout=2)
        if router._thread.is_alive():
            raise TimeoutError("Step5 router thread did not terminate")
        loop.close()
    logger.info("Step5 router closed")


def _finish(router, result, watchdog):
    if not getattr(router, "_step5_joined", False):
        raise RuntimeError("Step5 HTTP drain not confirmed")
    router._step5_joined = False
    schedulers = list(result.scheduler_procs)
    # Engine keeps the local scheduler and detokenizer Process objects here.
    handles = dict(zip(watchdog._names, watchdog._processes, strict=True))
    detok = handles.pop("detokenizer")
    if len(schedulers) != 8 or schedulers != list(handles.values()):
        raise RuntimeError("Unexpected Step5 scheduler topology")
    watchdog.stop()
    if not all(proc.is_alive() for proc in [*schedulers, detok]):
        raise RuntimeError("Step5 child exited before shutdown")
    _on_router(router, _dispatch)
    logger.info("Step5 parent sent ShutdownReq")
    # Step5's default HiCache can pin about 100 GB per scheduler. Give all
    # ranks a single deadline for unregistering their host buffers.
    _join("schedulers", schedulers, 60)
    if not detok.is_alive():
        raise RuntimeError(f"Step5 detokenizer exited before stop: {detok.exitcode}")
    (router._step5_drain / f"stop-{detok.pid}").touch(exist_ok=False)
    detok.terminate()
    _join("detokenizer", [detok], 5)
    if not (router._step5_drain / f"done-{detok.pid}").is_file():
        raise RuntimeError("Step5 detokenizer did not acknowledge cleanup")
    logger.info("Step5 detokenizer cleanup confirmed")


@contextmanager
def supervise(ports, router, result, watchdog):
    path = directory(ports)
    if path is None:
        yield
        return
    path.mkdir(mode=0o700)
    router._step5_drain = path
    try:
        try:
            yield
            _finish(router, result, watchdog)
        finally:
            _close_router(router)
    except BaseException:
        logger.exception("Step5 shutdown incomplete, using launcher cleanup")
        raise
    finally:
        shutil.rmtree(path)


class DetokenizerStop(BaseException):
    pass


def install_detokenizer_stop(path):
    if path is None:
        return
    marker = path / f"stop-{os.getpid()}"

    def stop(signum, frame):
        if not marker.is_file():
            raise SystemExit(1)
        raise DetokenizerStop

    signal.signal(signal.SIGTERM, stop)


def confirm_detokenizer(path):
    (path / f"done-{os.getpid()}").touch(exist_ok=False)
    logger.info("Step5 detokenizer drained pid=%d", os.getpid())


def release_decode_graphs(scheduler):
    """Drop target and draft NCCL graph callbacks before communicator teardown."""
    import torch
    from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
        release_decode_cuda_graph,
    )

    runner = scheduler.tp_worker.model_runner
    release_decode_cuda_graph(decode_runner=runner.decode_cuda_graph_runner, eager_runner=runner.eager_runner)
    runner.decode_cuda_graph_runner = None

    draft = getattr(scheduler.draft_worker, "draft_worker", None)
    extension = getattr(draft, "cuda_graph_runner_for_draft_extend", None)
    if extension is not None:
        # Multi-layer EAGLE stores a combined graph on its first step, or
        # individual graphs on each active step. A single runner owns its backend.
        for step in getattr(extension, "runners", (extension,)):
            if step is not None:
                step.backend.cleanup()
        torch.cuda.synchronize()
        draft.cuda_graph_runner_for_draft_extend = None
    logger.info("Step5 decode graphs released (draft=%s)", extension is not None)


def release_prefill_graphs():
    """Reset CP graphs captured on demand, even with engine graphs disabled."""
    import sys

    import torch

    # Only touch modules already loaded by this rank. Captured FFN collectives
    # keep NCCL callbacks alive until all graphs sharing the pool are reset.
    counts = {}
    torch.cuda.synchronize()
    for name, key in (("prefill_graph", "_STATE"), ("prefill_projection", "_ARENAS")):
        module = sys.modules.get(f"sglang.srt.models.{name}")
        counts[name] = 0
        if module is None:
            continue
        arenas = getattr(module, key)
        for arena in arenas.values():
            for graph in arena.graphs.values():
                graph.reset()
                counts[name] += 1
            arena.graphs.clear()
        arenas.clear()
    torch.cuda.synchronize()
    logger.info("Step5 prefill graphs released %s", counts)
