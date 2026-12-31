import json
import unittest

from serving_probe import verify


class ServingProbe(unittest.TestCase):
    def test_plain(self):
        raw = json.dumps({"choices": [{"message": {"content": " 42.\n"}}]})
        self.assertEqual(verify(raw, False, "42")["answer"].strip(), "42.")

    def test_stream(self):
        lines = [
            ": keepalive",
            'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            'data: {"choices":[{"delta":{"content":"73"}}]}',
            'data:{"choices":[{"delta":{"content":"915"}}]}',
            'data: {"choices":[],"usage":{"prompt_tokens":20800}}',
            "data: [DONE]",
        ]
        result = verify("\r\n\r\n".join(lines), True, "73915")
        self.assertEqual(result["usage"]["prompt_tokens"], 20800)
        with self.assertRaisesRegex(ValueError, "ended before"):
            verify("\n".join(lines[:-1]), True, "73915")

    def test_reject_reasoning_and_errors(self):
        raw = 'data: {"choices":[{"delta":{"reasoning_content":"42"}}]}\ndata: [DONE]'
        with self.assertRaisesRegex(ValueError, "visible answer"):
            verify(raw, True, "42")
        with self.assertRaisesRegex(ValueError, "server error"):
            verify('data: {"error":"not ready"}\ndata: [DONE]', True, "42")
