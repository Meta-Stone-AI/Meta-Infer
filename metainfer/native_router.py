"""SGLang 1.0 discovers P/D roles and bootstrap ports from worker metadata."""

import subprocess
import time

BINARY = "/opt/sglang/bin/sgl-router"


def command(options, served_model):
    argv = [
        BINARY,
        "--model-id",
        served_model,
        "--no-tokenizer",
        "--worker-urls",
        options["--prefill"][0],
        options["--decode"][0],
    ]
    for key in ("--host", "--port", "--policy", "--request-timeout-secs", "--log-level"):
        argv.extend([key, *options[key]])
    for key in ("--chat-routing", "--shutdown-drain-secs"):
        if key in options:
            argv.extend([key, *options[key]])
    if "--disable-retries" in options:
        argv.extend(["--retry-max-attempts", "1"])
    return argv


def check(argv):
    # Do not probe any real worker or occupy a serving port during --check.
    args = list(argv)
    args[args.index("--host") + 1] = "127.0.0.1"
    args[args.index("--port") + 1] = "0"
    i = args.index("--worker-urls") + 1
    args[i : i + 2] = ["http://127.0.0.1:1", "http://127.0.0.1:2"]
    with subprocess.Popen(args) as proc:
        try:
            time.sleep(2)
            if proc.poll() is not None:
                raise ValueError("sgl-router failed to start")
            print("PASS: native sgl-router started with isolated endpoints")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
