import io
import json
import unittest
from unittest.mock import patch

from models.step5 import warmup as warmup_step5


class WarmupTests(unittest.TestCase):
    def test_serial_prefixes(self):
        calls = []

        def respond(request, timeout):
            self.assertEqual(request.full_url, "http://localhost/v1/chat/completions")
            self.assertEqual(timeout, 7)
            ids = json.loads(request.data)["input_ids"]
            calls.append(ids)
            return io.BytesIO(
                json.dumps(
                    {
                        "usage": {"prompt_tokens": len(ids), "completion_tokens": 4},
                        "choices": [{"finish_reason": "length"}],
                    }
                ).encode()
            )

        with patch.object(warmup_step5, "urlopen", side_effect=respond):
            warmup_step5.warmup("http://localhost/", "step5", 7)
        self.assertEqual(tuple(map(len, calls)), warmup_step5.LENGTHS)
        self.assertEqual(len({tuple(ids[:256]) for ids in calls}), 12)

    def test_incomplete_request_stops_warmup(self):
        body = b'{"usage":{"prompt_tokens":3840,"completion_tokens":2}}'
        with patch.object(warmup_step5, "urlopen", return_value=io.BytesIO(body)) as send:
            with self.assertRaises(RuntimeError):
                warmup_step5.warmup("http://localhost", "step5", 7)
        send.assert_called_once()
