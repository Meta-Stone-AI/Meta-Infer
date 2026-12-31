"""HY4 traffic readiness requires an end-to-end response deadline."""

import contextlib
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


from tools import warmup_hy4 as warmup


class WarmupDeadlineTests(unittest.TestCase):
    def test_socket_timeout_and_unrounded_end_to_end_deadline(self):
        response = {
            "choices": [{"message": {"content": "15"}}],
            "usage": {
                "prompt_tokens": 196608,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        }
        for elapsed, timed_out in ((89.9996, False), (90.0004, True)):
            with self.subTest(elapsed=elapsed):
                clock = SimpleNamespace(time_ns=lambda: 1, monotonic=Mock(side_effect=[100, 100 + elapsed]))
                with (
                    patch.object(warmup, "time", clock),
                    patch.object(warmup, "urlopen") as urlopen,
                    contextlib.redirect_stdout(io.StringIO()) as output,
                ):
                    urlopen.return_value = io.BytesIO(json.dumps(response).encode())
                    args = ("http://127.0.0.1", "hy4", "verify", 90)
                    if timed_out:
                        with self.assertRaisesRegex(SystemExit, "end-to-end deadline"):
                            warmup.check(*args)
                    else:
                        warmup.check(*args)
                    self.assertEqual(urlopen.call_args.kwargs["timeout"], 90)
                    self.assertEqual(json.loads(output.getvalue())["elapsed_s"], 90.0)
