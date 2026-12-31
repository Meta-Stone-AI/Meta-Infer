"""Check a fresh HY4 P/D deployment through its OpenAI-compatible endpoint."""

import argparse
import json
import os
import re
import time
from urllib.request import Request, urlopen


def check(base_url, model, phase, timeout):
    # Distinct first pages ensure the verification exercises cold KV on warm JIT.
    marker = f"HY4-{phase}-{time.time_ns()}"
    prompt = (
        (marker + " ") * 256
        + "\n"
        + ("The warehouse inventory lists crates, pallets, shelves and cartons.\n" * 13120)
        + "\n "
        + marker
        + " . What is seven plus eight? Answer with the number only."
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"reasoning_effort": "no_think"},
        "temperature": 0,
        "max_tokens": 32,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    req = Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        json.dumps(payload).encode(),
        headers,
    )
    start = time.monotonic()
    with urlopen(req, timeout=timeout) as response:
        result = json.load(response)
    elapsed = time.monotonic() - start
    usage = result["usage"]
    answer = result["choices"][0]["message"]["content"]
    receipt = {
        "phase": phase,
        "elapsed_s": round(elapsed, 3),
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "answer": answer,
    }
    print(json.dumps(receipt), flush=True)
    if elapsed > timeout:
        raise SystemExit(f"{phase} exceeded its {timeout:g}s end-to-end deadline ({elapsed:.6f}s)")
    if not 196608 <= receipt["prompt_tokens"] <= 230000:
        raise SystemExit("Warmup did not exercise the 192K context range")
    if not re.fullmatch(r"\s*15[.!]?\s*", answer or ""):
        raise SystemExit("Warmup answer did not match the expected result")
    # Usage is optional at some entry points, but any reported hit must be zero.
    if receipt["cached_tokens"] not in (0, None):
        raise SystemExit("The probe unexpectedly hit a cached prefix")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="hy4-experts-nvfp4")
    parser.add_argument("--warmup-timeout", type=int, default=900)
    parser.add_argument("--verify-timeout", type=int, default=90)
    args = parser.parse_args()
    check(args.base_url, args.model, "warmup", args.warmup_timeout)
    check(args.base_url, args.model, "verify", args.verify_timeout)


if __name__ == "__main__":
    main()
