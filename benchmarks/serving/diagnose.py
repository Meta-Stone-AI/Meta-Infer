"""Run serial, loopback-only chat diagnostics or compare two completed directories."""

import argparse
import hashlib
import http.client
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import platform
import re
import secrets
import statistics
import sys
import time
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("hy4", "glm53", "step5", "glm53-flash-fp8", "glm53-flash-nvfp4", "dsv41-flash", "native")
PHASES = ("control", "fresh", "reuse")
METRICS = ("ttft_ms", "elapsed_ms", "prompt_tokens", "completion_tokens", "cached_tokens")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def endpoint(url):
    parts = urlsplit(url)
    if (
        parts.scheme != "http"
        or parts.hostname not in ("127.0.0.1", "::1", "localhost")
        or parts.username is not None
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
        or not parts.port
    ):
        raise ValueError("Use a loopback HTTP base URL with an explicit port, e.g. http://127.0.0.1:31675")
    return ("127.0.0.1" if parts.hostname == "localhost" else parts.hostname), parts.port


def settings(args):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    keys = {"repeats", "records_per_side", "timeout_seconds", "max_tokens"}
    if not isinstance(config, dict) or config.keys() - keys:
        raise ValueError("Unexpected configuration keys")
    config.setdefault("max_tokens", 2048 if args.profile == "step5" else 512)
    for key in sorted(keys):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    workload = json.loads((ROOT / "workloads/retrieval.json").read_text(encoding="utf-8"))
    body = dict(
        model=args.model,
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=config["max_tokens"],
    )
    if args.profile == "hy4":
        body["chat_template_kwargs"] = {"reasoning_effort": "no_think"}
    elif args.profile.startswith("glm53"):
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return dict(
        profile=args.profile,
        config=config,
        workload=workload,
        request=body,
        client_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def prompts(protocol, seed):
    workload, config = protocol["workload"], protocol["config"]
    yield 0, "control", workload["control"], "42"
    filler = workload["record"] * config["records_per_side"]
    for index in range(1, config["repeats"] + 1):
        nonce = hashlib.sha256(f"{seed}:{index}".encode()).hexdigest()[:16]
        prefix = nonce + "\n" + filler + workload["needle"] + filler
        for phase, suffix in (("fresh", "A"), ("reuse", "B")):
            yield index, phase, f"{prefix}Question {suffix}. {workload['question']}", "73915"


def parse_stream(events):
    pieces, ttft, usage = [], None, None
    for elapsed_ms, line in events:
        if not line.startswith(b"data:"):
            continue
        value = line[5:].strip()
        if value == b"[DONE]":
            if ttft is None:
                raise ValueError("No visible answer")
            counters = usage or {}
            details = counters.get("prompt_tokens_details") or {}
            return dict(
                answer="".join(pieces).strip(),
                ttft_ms=ttft,
                usage=usage,
                cached_tokens=details.get("cached_tokens", counters.get("cached_tokens")),
            )
        event = json.loads(value)
        if "error" in event:
            raise ValueError("Server error in SSE stream")
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            if choice.get("index", 0) == 0:
                text = choice["delta"].get("content") or ""
                if ttft is None and text.strip():
                    ttft = elapsed_ms
                pieces.append(text)
    raise ValueError("Stream ended before [DONE]")


def measure(address, timeout, path, request, expected):
    data = json.dumps(request, ensure_ascii=False).encode()
    path.with_suffix(".request.json").write_bytes(data)
    connection = http.client.HTTPConnection(*address, timeout=timeout)
    events = []
    row = {"sample": path.name, "ok": False}
    start = time.perf_counter_ns()
    try:
        connection.request(
            "POST", "/v1/chat/completions", data, {"Content-Type": "application/json", "Connection": "close"}
        )
        with connection.getresponse() as response:
            row["http_status"] = response.status
            for line in response:
                elapsed_ms = (time.perf_counter_ns() - start) / 1e6
                events.append((elapsed_ms, line))
        row["elapsed_ms"] = events[-1][0] if events else None
        if row["http_status"] != 200:
            raise ValueError(f"HTTP {row['http_status']}")
        row.update(parse_stream(events))
        if row["answer"] not in (expected, expected + ".", expected + "!"):
            raise ValueError(f"Expected visible answer {expected}")
        row["ok"] = True
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, AttributeError) as error:
        row["error"] = f"{type(error).__name__}: {error}"
    finally:
        connection.close()
        path.with_suffix(".sse").write_bytes(b"".join(line for _, line in events))
        write_json(path.with_suffix(".arrival_ms.json"), [elapsed for elapsed, _ in events])
    return row


def summarize(rows):
    summary = {"requests": len(rows), "failures": sum(not row["ok"] for row in rows)}
    for phase in PHASES:
        good = [row for row in rows if row["phase"] == phase and row["ok"]]
        stats = {"valid": len(good)}
        for key in METRICS:
            values = [row.get(key, (row["usage"] or {}).get(key)) for row in good]
            known = [value for value in values if type(value) in (int, float) and value >= 0]
            stats[key] = {"reported": len(known), "median": statistics.median(known) if known else None}
        summary[phase] = stats
    return summary


def run(args):
    address = endpoint(args.url)
    protocol = settings(args)
    seed = args.seed or secrets.token_hex(8)
    if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", seed):
        raise ValueError("Use a short alphanumeric seed with optional hyphens and underscores")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    write_json(
        root / "metadata.json",
        dict(
            protocol=protocol,
            seed=seed,
            url=args.url,
            label=args.label,
            revision=args.revision,
            hardware=args.hardware,
            python=platform.python_version(),
            started_utc=datetime.now(timezone.utc).isoformat(),
        ),
    )
    rows = []
    with (root / "samples.jsonl").open("w", encoding="utf-8") as log:
        for index, phase, prompt, expected in prompts(protocol, seed):
            body = dict(protocol["request"], messages=[{"role": "user", "content": prompt}])
            path = root / f"{index:03d}-{phase}"
            row = measure(address, protocol["config"]["timeout_seconds"], path, body, expected)
            row.update(round=index, phase=phase)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
            if not row["ok"]:
                print(f"{path.name}: {row['error']}", file=sys.stderr)
                break
    summary = summarize(rows)
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return int(bool(summary["failures"]))


def verify_samples(root, meta, rows):
    """Replay the recorded client inputs and SSE lines before comparing medians."""
    protocol = meta["protocol"]
    for row, (index, phase, prompt, expected) in zip(rows, prompts(protocol, meta["seed"]), strict=True):
        name = f"{index:03d}-{phase}"
        path = root / name
        body = dict(protocol["request"], messages=[{"role": "user", "content": prompt}])
        if json.loads(path.with_suffix(".request.json").read_bytes()) != body:
            raise ValueError(f"{name}: request differs from the recorded protocol")
        times = json.loads(path.with_suffix(".arrival_ms.json").read_bytes())
        with path.with_suffix(".sse").open("rb") as response:
            lines = list(response)
        if (
            not isinstance(times, list)
            or not times
            or len(times) != len(lines)
            or any(type(t) not in (float, int) or not math.isfinite(t) or t < 0 for t in times)
            or any(a > b for a, b in zip(times, times[1:]))
        ):
            raise ValueError(f"{name}: invalid arrival times")
        parsed = parse_stream(zip(times, lines))
        if parsed["answer"] not in (expected, expected + ".", expected + "!"):
            raise ValueError(f"{name}: incorrect visible answer")
        usage = parsed["usage"] or {}
        cached = parsed["cached_tokens"]
        total = usage.get("prompt_tokens")
        if any(
            type(n) is not int or n < 0
            for n in (cached, total, usage.get("completion_tokens"))
            if n is not None
        ):
            raise ValueError(f"{name}: invalid token count")
        if cached is not None and total is not None and cached > total:
            raise ValueError(f"{name}: cache exceeds prompt length")
        replay = dict(
            sample=name, round=index, phase=phase, ok=True, http_status=200, elapsed_ms=times[-1], **parsed
        )
        if row != replay:
            raise ValueError(f"{name}: sample differs from raw evidence")


def compare(args):
    results = []
    for root in (args.baseline, args.candidate):
        meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        result = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        rows = [
            json.loads(line) for line in (root / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        if result != summarize(rows):
            raise ValueError(f"Results do not match saved samples: {root}")
        repeats = meta["protocol"]["config"]["repeats"]
        if result["failures"] or [result[key]["valid"] for key in PHASES] != [1, repeats, repeats]:
            raise ValueError(f"Failed or incomplete run: {root}")
        verify_samples(root, meta, rows)
        results.append((meta, result))
    (a, before), (b, after) = results
    if a["protocol"] != b["protocol"]:
        raise ValueError("Incompatible model, request settings, workload or client version")
    report = {"baseline": str(args.baseline), "candidate": str(args.candidate)}
    for phase in ("fresh", "reuse"):
        report[phase] = {}
        for metric in METRICS:
            left, right = before[phase][metric], after[phase][metric]
            delta = None if None in (left["median"], right["median"]) else right["median"] - left["median"]
            report[phase][metric] = dict(baseline=left, candidate=right, median_delta=delta)
    print(json.dumps(report, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    client = commands.add_parser("run", help="Run a control request followed by long prefix pairs")
    client.add_argument("--url", required=True)
    client.add_argument("--profile", choices=PROFILES, required=True)
    client.add_argument("--model", required=True)
    client.add_argument("--output", type=Path, required=True)
    client.add_argument("--config", type=Path, default=ROOT / "configs/diagnostic.json")
    for key in ("repeats", "records-per-side", "timeout-seconds", "max-tokens"):
        client.add_argument("--" + key, type=int)
    client.add_argument("--seed", help="Prefix identifier. Defaults to a fresh random value.")
    client.add_argument("--revision", help="Served image or source revision")
    client.add_argument("--hardware", help="GPU model and topology")
    client.add_argument("--label", help="Condition being evaluated")
    client.set_defaults(action=run)
    diff = commands.add_parser("compare", help="Report candidate minus baseline medians")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.set_defaults(action=compare)
    args = parser.parse_args(argv)
    try:
        return args.action(args)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
