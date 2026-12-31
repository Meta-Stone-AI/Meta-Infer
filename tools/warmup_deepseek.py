"""Warm representative concurrent prefill shapes, then empty the KV cache."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from urllib.request import Request, urlopen

SHAPES = ((2052, 1792, 3), (8196, 7680, 3), (32772, 30976, 2))


def requests_for(length, shared, concurrency):
    if not 0 < shared < length or concurrency < 2:
        raise ValueError("invalid warmup shape")
    return [
        {
            "input_ids": [16] * shared + [16 + i] * (length - shared),
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": 8,
                "ignore_eos": True,
            },
            "stream": False,
        }
        for i in range(concurrency)
    ]


def http(base_url, route, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(
        base_url.rstrip("/") + route,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        data = response.read().decode()
    if route == "/generate":
        return json.loads(data)
    return data


def warmup(transport):
    transport("/ready")
    outcomes = []
    try:
        for length, shared, concurrency in SHAPES:
            if "flushed" not in transport("/flush_cache").lower():
                raise RuntimeError("KV flush failed")
            payloads = requests_for(length, shared, concurrency)
            barrier = threading.Barrier(concurrency)

            def generate(payload):
                barrier.wait(timeout=30)
                result = transport("/generate", payload)
                meta = result["meta_info"]
                if meta.get("completion_tokens") != 8:
                    raise ValueError(f"incomplete warmup: {meta}")
                if meta.get("finish_reason", {}).get("type") != "length":
                    raise ValueError(f"unexpected warmup finish: {meta}")
                return {
                    "prompt_tokens": meta.get("prompt_tokens"),
                    "completion_tokens": meta["completion_tokens"],
                    "cached_tokens": meta.get("cached_tokens"),
                }

            start = time.time()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                rows = list(pool.map(generate, payloads))
            outcomes.append(
                {
                    "input_tokens": length,
                    "shared_tokens": shared,
                    "concurrency": concurrency,
                    "requests": rows,
                    "start_epoch": start,
                    "end_epoch": time.time(),
                }
            )
    finally:
        flushed = transport("/flush_cache")
        if "flushed" not in flushed.lower():
            raise RuntimeError("final KV flush failed")
    return {
        "status": "PASS",
        "requests": 8,
        "output_tokens": 64,
        "post_warmup_kv": "EMPTY",
        "shapes": outcomes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = warmup(lambda route, payload=None: http(args.url, route, payload))
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as handle:
            handle.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
