"""Exercise the Step5 shutdown protocol without importing SGLang or CUDA."""

import asyncio
import importlib.util
import os
import signal
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

SOURCE = Path(__file__).resolve().parents[1] / "models/step5/source"
spec = importlib.util.spec_from_file_location("step5_shutdown", SOURCE / "python/srt/step5_shutdown.py")
stop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stop)


def process(pid, code=0):
    return NS(pid=pid, exitcode=code, is_alive=Mock(return_value=True), join=Mock(), terminate=Mock())


class Step5Shutdown(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.serving = NS(
            tokenizer_worker_num=4,
            detokenizer_worker_num=1,
            skip_tokenizer_init=False,
            enable_http2=False,
            enable_http_worker_reuseport=False,
        )
        parallel = NS(nnodes=1, dp_size=1, attn_dp_size=1, pp_size=2, tp_size=4)
        self.force = Mock(return_value=False)
        self.events = []

        async def send(socket, obj):
            self.assertIs(threading.current_thread(), self.router._thread)
            self.assertIs(socket, self.router.send_to_scheduler)
            self.assertCountEqual(self.events, ["forward", "backward"])
            self.events.append(obj)

        modules = {
            "sglang.srt.runtime_context": NS(
                get_serving=lambda: self.serving,
                get_parallel=lambda: parallel,
                get_disagg=lambda: NS(disaggregation_mode="prefill"),
            ),
            "sglang.srt.environ": NS(envs=NS(SGLANG_FORCE_SHUTDOWN=NS(get=self.force))),
            "sglang.srt.managers.io_struct": NS(ShutdownReq=lambda: "dispatch", async_sock_send=send),
        }
        for context in [
            patch.dict(sys.modules, modules),
            patch.object(tempfile, "tempdir", tmp.name),
            patch.dict(os.environ, METAINFER_MODEL="step5", METAINFER_ROLE="prefill"),
        ]:
            context.start()
            self.addCleanup(context.stop)
        self.ports = NS(instance_id="0123456789ab")
        self.path = stop.directory(self.ports)
        self.router = NS(_step5_drain=self.path)
        self.ranks = [process(i) for i in range(8)]
        self.detok = process(8)
        self.result = NS(scheduler_procs=self.ranks)
        self.watchdog = NS(
            _names=[f"scheduler_{i}" for i in range(8)] + ["detokenizer"],
            _processes=self.ranks + [self.detok],
            stop=Mock(),
        )
        self.workers = [NS(process=process(i, -signal.SIGTERM)) for i in range(10, 14)]

    def start_router(self):
        router = self.router
        loop = router._loop = asyncio.new_event_loop()
        router._thread = threading.Thread(target=loop.run_forever, daemon=True)
        router._thread.start()

        async def forward(direction):
            try:
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)
                self.events.append(direction)

        def close():
            self.assertIs(threading.current_thread(), router._thread)
            self.assertTrue(router._task.cancelled() and router._handle_task.cancelled())
            self.assertIn("forward", self.events)
            self.assertIn("backward", self.events)
            self.events.append("sockets")

        router._task = asyncio.run_coroutine_threadsafe(forward("forward"), loop)
        router._handle_task = asyncio.run_coroutine_threadsafe(forward("backward"), loop)
        router.socket_mapping = NS(clear_all_sockets=close)
        router.send_to_scheduler = Mock()
        router.receive_from_worker = Mock()
        router.recv_from_detokenizer = Mock()
        router.load_snapshot_reader = None
        asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=2)

    def test_scoped_and_private(self):
        with patch.dict(os.environ, METAINFER_MODEL="hy4"):
            self.assertIsNone(stop.directory(self.ports))
        with patch.dict(os.environ, METAINFER_ROLE="decode"):
            self.assertIsNone(stop.directory(self.ports))
        for key, value in (
            ("tokenizer_worker_num", 1),
            ("enable_http2", True),
            ("enable_http_worker_reuseport", True),
            ("detokenizer_worker_num", 2),
        ):
            with self.subTest(key=key), patch.object(self.serving, key, value):
                self.assertIsNone(stop.directory(self.ports))
        for invalid in ("", "../other"):
            with self.assertRaises(ValueError):
                stop.directory(NS(instance_id=invalid))
        self.path.mkdir()
        with self.assertRaises(FileExistsError), stop.supervise(self.ports, None, None, None):
            self.fail("stale directory accepted")

    def test_worker_confirmation_requires_drained_ready_state(self):
        self.path.mkdir()
        worker = NS(_step5_drain=self.path, server_status=NS(name="Starting"), rid_to_state={})
        for status, forced in (("Starting", False), ("UnHealthy", False), ("Up", True)):
            worker.server_status.name = status
            self.force.return_value = forced
            with self.assertRaises(RuntimeError):
                asyncio.run(stop.confirm_worker(worker))
        self.force.return_value = False
        worker.rid_to_state[1] = True
        with patch.object(asyncio, "sleep", side_effect=TimeoutError), self.assertRaises(TimeoutError):
            asyncio.run(stop.confirm_worker(worker))
        self.assertFalse(list(self.path.iterdir()))
        worker.rid_to_state.clear()
        asyncio.run(stop.confirm_worker(worker))
        self.assertTrue((self.path / str(os.getpid())).is_file())

    def test_missing_or_failed_worker_cannot_trigger_shutdown(self):
        self.path.mkdir()
        for worker in self.workers[:-1]:
            (self.path / str(worker.process.pid)).touch()
        with self.assertRaisesRegex(RuntimeError, "acknowledgements"):
            stop.join_workers(self.router, self.workers)
        (self.path / "13").touch()
        for code in (-9, 1, None):
            self.workers[-1].process.exitcode = code
            with self.assertRaisesRegex(RuntimeError, "abnormal"):
                stop.join_workers(self.router, self.workers)
        with self.assertRaisesRegex(RuntimeError, "not confirmed"):
            stop._finish(self.router, self.result, self.watchdog)
        self.watchdog.stop.assert_not_called()

    def test_single_dispatch_and_owner_thread_cleanup(self):
        self.start_router()

        def stopped():
            self.assertTrue((self.path / "stop-8").is_file())
            self.assertTrue(all(rank.join.called for rank in self.ranks))
            with patch.object(os, "getpid", return_value=8):
                stop.confirm_detokenizer(self.path)

        self.detok.terminate.side_effect = stopped
        with stop.supervise(self.ports, self.router, self.result, self.watchdog):
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o700)
            for child in self.workers:
                (self.path / str(child.process.pid)).touch()
            stop.join_workers(self.router, self.workers)
        self.assertEqual(self.events[2:], ["dispatch", "sockets"])
        self.assertFalse(self.router._thread.is_alive())
        self.assertTrue(self.router._loop.is_closed())
        self.assertFalse(self.path.exists())
        self.watchdog.stop.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "not confirmed"):
            stop._finish(self.router, self.result, self.watchdog)

    def test_abnormal_http_exit_closes_router_without_dispatch(self):
        self.start_router()
        with self.assertLogs(stop.logger, level="ERROR"), self.assertRaisesRegex(ValueError, "failed"):
            with stop.supervise(self.ports, self.router, self.result, self.watchdog):
                raise ValueError("failed")
        self.assertCountEqual(self.events, ["forward", "backward", "sockets"])
        self.assertTrue(self.router._loop.is_closed())

    def test_detokenizer_needs_fresh_child_ack_and_zero_exit(self):
        for alive, code, error in (
            (False, 0, "before stop"),
            (True, 0, "acknowledge"),
            (True, 1, "abnormal"),
        ):
            self.start_router()
            self.detok.is_alive.side_effect = [True, alive]
            self.detok.exitcode = code
            with self.subTest(alive=alive, code=code), self.assertLogs(stop.logger, level="ERROR"):
                with self.assertRaisesRegex(RuntimeError, error):
                    with stop.supervise(self.ports, self.router, self.result, self.watchdog):
                        self.router._step5_joined = True
            self.assertEqual(self.events.count("dispatch"), 1)
            self.events.clear()

    def test_shared_deadline_and_failed_rank(self):
        self.ranks[0].exitcode = None
        with patch.object(stop.time, "monotonic", side_effect=[10, 10, 20, 30, 40, 41, 42, 43, 44]):
            with self.assertRaisesRegex(RuntimeError, "schedulers incomplete"):
                stop._join("schedulers", self.ranks, 30)
        self.assertEqual(
            [p.join.call_args.kwargs["timeout"] for p in self.ranks], [30, 20, 10, 0, 0, 0, 0, 0]
        )

    def test_timeout_consumes_dispatch_permission(self):
        self.router._step5_joined = True
        self.router._loop = Mock()
        self.router._thread = Mock()
        action = Mock(return_value="send-once")
        future = Mock()
        future.result.side_effect = TimeoutError()
        with (
            patch.object(stop, "_dispatch", action),
            patch.object(asyncio, "run_coroutine_threadsafe", return_value=future),
        ):
            with self.assertRaises(TimeoutError):
                stop._finish(self.router, self.result, self.watchdog)
            with self.assertRaisesRegex(RuntimeError, "not confirmed"):
                stop._finish(self.router, self.result, self.watchdog)
        action.assert_called_once_with(self.router)
        future.cancel.assert_called_once_with()
        self.detok.terminate.assert_not_called()


class Step5DecodeShutdown(unittest.TestCase):
    def setUp(self):
        self.events = Mock()
        modules = {
            "torch": NS(cuda=self.events.cuda),
            "sglang.srt.model_executor.model_runner_components.cuda_graph_setup": NS(
                release_decode_cuda_graph=self.events.release,
            ),
        }
        context = patch.dict(sys.modules, modules)
        context.start()
        self.addCleanup(context.stop)
        self.runner = NS(decode_cuda_graph_runner="target", eager_runner="eager")
        self.draft = NS(cuda_graph_runner_for_draft_extend=None)
        self.scheduler = NS(
            tp_worker=NS(model_runner=self.runner),
            draft_worker=NS(draft_worker=self.draft),
        )

    def test_target_and_active_draft_steps_are_released_in_order(self):
        from unittest.mock import call

        self.draft.cuda_graph_runner_for_draft_extend = NS(
            runners=[NS(backend=self.events.first), None, NS(backend=self.events.last)]
        )
        stop.release_decode_graphs(self.scheduler)
        self.assertEqual(
            self.events.mock_calls,
            [
                call.release(decode_runner="target", eager_runner="eager"),
                call.first.cleanup(),
                call.last.cleanup(),
                call.cuda.synchronize(),
            ],
        )
        self.assertIsNone(self.runner.decode_cuda_graph_runner)
        self.assertIsNone(self.draft.cuda_graph_runner_for_draft_extend)

    def test_disabled_and_single_draft_graph(self):
        stop.release_decode_graphs(self.scheduler)
        self.events.cuda.synchronize.assert_not_called()
        self.draft.cuda_graph_runner_for_draft_extend = NS(backend=self.events.single)
        stop.release_decode_graphs(self.scheduler)
        self.events.single.cleanup.assert_called_once_with()
        self.events.cuda.synchronize.assert_called_once_with()

    def test_graph_reset_failure_propagates_before_sync(self):
        active = NS(backend=self.events.first)
        self.draft.cuda_graph_runner_for_draft_extend = NS(runners=[active])
        self.events.first.cleanup.side_effect = RuntimeError("graph reset failed")
        with self.assertRaisesRegex(RuntimeError, "graph reset failed"):
            stop.release_decode_graphs(self.scheduler)
        self.events.cuda.synchronize.assert_not_called()
        self.assertIsNotNone(self.draft.cuda_graph_runner_for_draft_extend)


class Step5PrefillShutdown(unittest.TestCase):
    def setUp(self):
        self.events = Mock()
        self.ffn, self.projection = {}, {}
        self.modules = {
            "torch": NS(cuda=self.events.cuda),
            "sglang.srt.models.prefill_graph": NS(_STATE=self.ffn),
            "sglang.srt.models.prefill_projection": NS(_ARENAS=self.projection),
        }

    def test_release_graphs_in_all_streams_and_buckets(self):
        from unittest.mock import call

        self.ffn[0] = NS(graphs={160: self.events.a, 255: self.events.b})
        self.ffn[1] = NS(graphs={255: self.events.c})
        self.projection[0] = NS(graphs={1: self.events.d})
        arenas = [*self.ffn.values(), *self.projection.values()]
        with patch.dict(sys.modules, self.modules):
            stop.release_prefill_graphs()
        self.assertEqual(
            self.events.mock_calls,
            [
                call.cuda.synchronize(),
                call.a.reset(),
                call.b.reset(),
                call.c.reset(),
                call.d.reset(),
                call.cuda.synchronize(),
            ],
        )
        self.assertFalse(self.ffn or self.projection)
        self.assertTrue(all(not arena.graphs for arena in arenas))

    def test_idle_shutdown_does_not_load_graph_modules(self):
        with patch.dict(sys.modules, self.modules):
            sys.modules.pop("sglang.srt.models.prefill_graph")
            sys.modules.pop("sglang.srt.models.prefill_projection")
            stop.release_prefill_graphs()
            self.assertNotIn("sglang.srt.models.prefill_graph", sys.modules)
            self.assertNotIn("sglang.srt.models.prefill_projection", sys.modules)

    def test_failed_reset_does_not_mark_cache_released(self):
        self.ffn[0] = NS(graphs={160: self.events.a})
        self.events.a.reset.side_effect = RuntimeError("graph reset failed")
        with patch.dict(sys.modules, self.modules):
            with self.assertRaisesRegex(RuntimeError, "graph reset failed"):
                stop.release_prefill_graphs()
        self.assertIn(160, self.ffn[0].graphs)
        self.events.cuda.synchronize.assert_called_once_with()
