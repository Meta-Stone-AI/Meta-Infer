"""Review one Meta-Infer worker's full logs and Docker .State after stopping it."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

TERM = re.compile(r"\b(?:SIGTERM received|Received SIGTERM|got SIGTERM)\b")
ERRORS = {
    "forced_schedulers": "Schedulers still alive",
    "child_crash": "crashed with exit code",
    "child_sigquit": "Received sigquit from a child process",
    "scheduler_error": "Scheduler hit an exception",
    "step5_incomplete": "Step5 shutdown incomplete",
    "traceback": "Traceback (most recent call last):",
}
WARNINGS = {
    "nccl": "NCCL WARN",
    "tcpstore_receive": "TCPStore.cpp:",
    "tcpstore_dump": "TCPStore check for dump key",
    "nanobind": "nanobind: leaked",
}


def review(state, lines):
    """Preserve warning counts by phase. A clean parent exit cannot clear a child failure."""
    if not isinstance(state, dict) or state.get("Status") != "exited":
        raise ValueError("Expected docker inspect .State after container exit")
    code = state.get("ExitCode")
    if type(code) is not int or type(state.get("OOMKilled")) is not bool:
        raise ValueError("Missing or invalid exit code or OOM status")
    failures = {}
    warnings = {"before_term": Counter(), "after_term": Counter()}
    termination = None
    for number, line in enumerate(lines, 1):
        if termination is None and TERM.search(line):
            termination = number
        for key, pattern in ERRORS.items():
            if pattern in line:
                failures.setdefault(key, number)
        for key, pattern in WARNINGS.items():
            if pattern in line:
                warnings["after_term" if termination else "before_term"][key] += 1
    if code or state["OOMKilled"] or failures or state.get("Error"):
        verdict = "failed"
    elif not termination or any(warnings.values()):
        verdict = "review"
    else:
        verdict = "clean"
    return {
        "result": verdict,
        "exit_code": code,
        "oom_killed": state["OOMKilled"],
        "engine_error": bool(state.get("Error")),
        "term_line": termination,
        "first_failure_lines": failures,
        "warning_lines": warnings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    try:
        with args.log.open(encoding="utf-8", errors="replace") as stream:
            report = review(json.loads(args.state.read_bytes()), stream)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))
    return {"clean": 0, "failed": 1, "review": 3}[report["result"]]


if __name__ == "__main__":
    raise SystemExit(main())
