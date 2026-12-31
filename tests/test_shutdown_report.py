import unittest

from release.check_shutdown import review


class ShutdownReport(unittest.TestCase):
    state = {"ExitCode": 0, "Status": "exited", "OOMKilled": False}

    def test_signal_forms(self):
        for line in ["SIGTERM received on node_rank 1", "Received SIGTERM, exiting.", "got SIGTERM"]:
            self.assertEqual(review(self.state, [line])["result"], "clean")

    def test_parent_success_does_not_hide_failure(self):
        for line in ["Schedulers still alive 15s", "crashed with exit code -9", "Step5 shutdown incomplete"]:
            self.assertEqual(review(self.state, ["Received SIGTERM", line])["result"], "failed")

    def test_state_and_absent_logs(self):
        for patch in [{"OOMKilled": True}, {"ExitCode": 137}, {"Error": "runtime failure"}]:
            self.assertEqual(review(self.state | patch, [])["result"], "failed")
        for patch in [{"Status": "running"}, {"ExitCode": False}, {"OOMKilled": 0}]:
            with self.assertRaises(ValueError):
                review(self.state | patch, [])
        self.assertEqual(review(self.state, [])["result"], "review")

    def test_frames_are_not_exceptions(self):
        report = review(
            self.state,
            [
                "NCCL WARN wrap_ibv_alloc_pd",
                "Received SIGTERM",
                "TCPStore.cpp:125 recvValue failed",
                "frame #1: c10::DistError::DistError",
                "nanobind: leaked 4 instances!",
            ],
        )
        self.assertEqual(report["result"], "review")
        self.assertEqual(report["warning_lines"]["before_term"], {"nccl": 1})
        self.assertEqual(report["warning_lines"]["after_term"], {"tcpstore_receive": 1, "nanobind": 1})
