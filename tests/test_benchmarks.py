"""Offline diagnostic tests using synthetic HTTP responses, without a server or a GPU."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.serving import diagnose


def stream(text, usage=None):
    event = {"choices": [{"delta": {"content": text}}], "usage": usage}
    return f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()


def response(data, status=200):
    body = io.BytesIO(data)
    body.status = status
    return body


class Diagnostics(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = [
            "run",
            "--url",
            "http://127.0.0.1:31675",
            "--model",
            "test",
            "--profile",
            "hy4",
            "--records-per-side",
            "2",
            "--seed",
            "demo",
            "--repeats",
            "2",
        ]

    def invoke(self, folder, replies, *extra):
        out = self.root / folder
        with (
            patch.object(diagnose.http.client, "HTTPConnection") as connection,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            connection.return_value.getresponse.side_effect = replies
            status = diagnose.main([*self.args, "--output", str(out), *extra])
            self.assertEqual(connection.call_count, len(replies))
            self.assertEqual(
                connection.return_value.request.call_args.args[:2], ("POST", "/v1/chat/completions")
            )
        return status, out

    def test_first_visible_token_and_error_events(self):
        events = [
            (1, b": keepalive"),
            (2, b'data: {"choices":[{"delta":{"reasoning_content":"42"}}]}'),
            (3, b'data: {"choices":[{"delta":{"content":" "}}]}'),
            (4, b'data: {"choices":[{"delta":{"content":"4"}}]}'),
            (6, b'data: {"choices":[{"delta":{"content":"2"}}]}'),
            (9, b'data: {"choices":[],"usage":{"prompt_tokens":31,"cached_tokens":0}}'),
            (10, b"data: [DONE]"),
        ]
        parsed = diagnose.parse_stream(events)
        self.assertEqual((parsed["answer"], parsed["ttft_ms"], parsed["cached_tokens"]), ("42", 4, 0))
        with self.assertRaisesRegex(ValueError, "No visible"):
            diagnose.parse_stream(events[:3] + events[-1:])
        with self.assertRaisesRegex(ValueError, "before"):
            diagnose.parse_stream(events[:-1])
        with self.assertRaisesRegex(ValueError, "Server error"):
            diagnose.parse_stream([(1, b'data: {"error":"failed"}')])

    def test_prefix_pairs_and_coverage(self):
        usage = {"prompt_tokens": 93, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 0}}
        replies = [response(stream("42"))]
        replies.extend(response(stream("73915", usage if i == 1 else None)) for i in range(4))
        status, out = self.invoke("a", replies)
        self.assertEqual(status, 0)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["requests"], 5)
        self.assertEqual(summary["fresh"]["cached_tokens"], {"reported": 0, "median": None})
        self.assertEqual(summary["reuse"]["cached_tokens"], {"reported": 1, "median": 0})
        self.assertEqual(summary["reuse"]["prompt_tokens"]["median"], 93)
        prompts = []
        for name in ("001-fresh", "001-reuse", "002-fresh"):
            request = json.loads((out / f"{name}.request.json").read_text())
            self.assertEqual(request["chat_template_kwargs"], {"reasoning_effort": "no_think"})
            self.assertTrue(request["stream_options"]["include_usage"])
            prompts.append(request["messages"][0]["content"])
        self.assertNotEqual(prompts[0], prompts[1])
        self.assertEqual(prompts[0].split("Question")[0], prompts[1].split("Question")[0])
        self.assertNotEqual(prompts[0].splitlines()[0], prompts[2].splitlines()[0])
        self.assertTrue((out / "001-fresh.arrival_ms.json").is_file())

    def test_preserve_failures_and_refuse_overwrite(self):
        for raw, code in (
            (b"bad gateway", 502),
            (stream("41"), 200),
            (b"data: {}\n", 200),
            (b"redirect", 302),
        ):
            folder = str(len(raw)) + "-" + str(code)
            status, out = self.invoke(folder, [response(raw, code)])
            self.assertEqual(status, 1)
            self.assertEqual((out / "000-control.sse").read_bytes(), raw)
            self.assertEqual(json.loads((out / "summary.json").read_text())["failures"], 1)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                diagnose.main([*self.args, "--output", str(out)])

    def test_reject_remote_urls_and_invalid_counts(self):
        for url in (
            "https://127.0.0.1:3",
            "http://example.org:8",
            "http://user@localhost:7",
            "http://[::1]:9/v1",
        ):
            with self.assertRaises(ValueError):
                diagnose.endpoint(url)
        self.assertEqual(diagnose.endpoint("http://[::1]:9000"), ("::1", 9000))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            diagnose.main([*self.args, "--repeats", "0", "--output", str(self.root / "invalid")])

    def test_compare_completed_compatible_runs_only(self):
        for name in ("a", "b", "c"):
            replies = [response(stream("42")), response(stream("73915")), response(stream("73915"))]
            self.invoke(name, replies, "--repeats", "1", "--max-tokens", "200" if name == "c" else "100")
        self.invoke("d", [response(stream("41"))], "--repeats", "1", "--max-tokens", "100")
        with redirect_stdout(io.StringIO()) as output:
            diagnose.main(["compare", str(self.root / "a"), str(self.root / "b")])
        self.assertIsNone(json.loads(output.getvalue())["reuse"]["cached_tokens"]["median_delta"])
        for name in ("c", "d"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                diagnose.main(["compare", str(self.root / "a"), str(self.root / name)])

    def test_compare_checks_raw_evidence_even_when_medians_are_unchanged(self):
        for name in ("reference", "changed"):
            replies = [response(stream("42")), response(stream("73915")), response(stream("73915"))]
            status, folder = self.invoke(name, replies, "--repeats", "1")
            self.assertEqual(status, 0)
        for extension, replacement in [
            ("request.json", b"{}"),
            ("arrival_ms.json", b"[1]"),
            ("arrival_ms.json", b"[4,3,2,1]"),
            ("sse", stream("73916")),
            ("sse", stream("73915", {"prompt_tokens": 2, "cached_tokens": 3})),
        ]:
            with self.subTest(extension=extension):
                path = folder / ("001-fresh." + extension)
                original = path.read_bytes()
                path.write_bytes(replacement)
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    diagnose.main(["compare", str(self.root / "reference"), str(folder)])
                path.write_bytes(original)

    def test_kernel_wrapper_syntax(self):
        subprocess.run(["bash", "-n", diagnose.ROOT / "kernels/run.sh"], check=True)
