"""Warm Step5 CP4 prefill graphs with serial requests through the router."""

import argparse
import json
import os
import random
import time
from urllib.request import Request, urlopen

# Exercise the 1024-row path first, then visit every CP4 bucket.
LENGTHS = (3840, 640, 960, 1280, 1792, 2304, 3072, 4096, 5120, 6144, 8192, 9856)


def warmup(base_url, model, timeout):
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    url = base_url.rstrip("/") + "/v1/chat/completions"
    for index, length in enumerate(LENGTHS):
        rng = random.Random(index)
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "Continue."}],
            "input_ids": [rng.randrange(500, 15000) for _ in range(length)],
            "temperature": 0,
            "stream": False,
            "ignore_eos": True,
            "max_tokens": 4,
            "seed": 42,
        }
        start = time.monotonic()
        with urlopen(Request(url, json.dumps(payload).encode(), headers), timeout=timeout) as r:
            response = json.load(r)
        usage = response["usage"]
        if (usage["prompt_tokens"], usage["completion_tokens"]) != (length, 4) or response["choices"][0][
            "finish_reason"
        ] != "length":
            raise RuntimeError(f"Unexpected Step5 warmup response at {length} tokens: {usage}")
        print(f"{length} tokens: {time.monotonic() - start:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:29800")
    parser.add_argument("--model", default="step5")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    warmup(args.base_url, args.model, args.timeout)
