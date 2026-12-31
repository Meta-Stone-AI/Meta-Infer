from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call

from mi_runtime.pp_shutdown import finish_prefill_shutdown


class PrefillShutdownTest(TestCase):
    def test_drained_pipeline(self):
        for size in (2, 4):
            for release in (None, {}, {"rid": False}):
                for rank in range(size):
                    with self.subTest(size=size, rank=rank, release=release):
                        self.check_stage(size, rank, release)

    def check_stage(self, size, rank, release):
        first, last = rank == 0, rank == size - 1
        end = "metainfer.pp.shutdown"
        requests = [object()]  # Stand-in for the control request from the tokenizer.
        # The tail can be PP-1 releases ahead even after all user requests finish.
        # The wire decoder returns [] for a zero-length dictionary.
        incoming = [end] if release is None else [release or []] * (size - 1) + [end]
        stage = Mock()
        stage.pp_group = SimpleNamespace(is_first_rank=first, is_last_rank=last)
        stage.world_group = SimpleNamespace(cpu_group=object())
        stage._pp_capacity_send_work = [] if last else ["capacity"]
        stage._pp_send_pyobj_to_next_stage.return_value = ["message"]
        stage._pp_send_reqs_to_next_stage.return_value = ["control"]
        stage._pp_recv_pyobj_from_prev_stage.side_effect = incoming

        finish_prefill_shutdown(stage, requests, release, ["transfer"], stage.barrier)

        expected = [call._pp_commit_comm_work(["transfer"])]
        pending = []
        if last or release is not None:
            payload = end if last else release
            expected.append(call._pp_send_pyobj_to_next_stage(payload, async_send=True))
            pending.append("message")
        if not last:
            expected.append(call._pp_send_reqs_to_next_stage(requests))
            expected.append(call._pp_send_capacity_digest())
            pending.append("control")
        if first:
            # Waiting on the outbound sends before receiving the marker can deadlock.
            expected.extend(call._pp_recv_pyobj_from_prev_stage() for _ in incoming)
        expected.extend(
            [
                call._pp_commit_comm_work(pending),
                call._pp_commit_comm_work(stage._pp_capacity_send_work),
                call.barrier(group=stage.world_group.cpu_group),
            ]
        )
        self.assertEqual(stage.mock_calls, expected)
