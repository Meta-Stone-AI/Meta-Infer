"""Check visible answers through a running OpenAI-compatible service."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


def parse_stream(lines):
    """Read OpenAI chat SSE events. Reasoning tokens never count as an answer."""
    pieces = []
    usage = None
    for line in lines:
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            return "".join(pieces), usage
        event = json.loads(payload)
        if "error" in event:
            raise ValueError(f"server error: {event['error']}")
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            if choice.get("index", 0) == 0:
                pieces.append(choice["delta"].get("content") or "")
    raise ValueError("stream ended before [DONE]")


def verify(raw, stream, expected):
    if stream:
        answer, usage = parse_stream(raw.splitlines())
    else:
        result = json.loads(raw)
        answer = result["choices"][0]["message"].get("content")
        usage = result.get("usage")
    if not answer or answer.strip().rstrip(".!") != expected:
        raise ValueError(f"expected visible answer {expected!r}, got {answer!r}")
    return {"stream": stream, "answer": answer, "usage": usage}


def probe(args, prompt, expected, stream):
    body = dict(
        model=args.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=2048 if args.profile == "step5" else 512,
        stream=stream,
    )
    if args.profile == "hy4":
        body["chat_template_kwargs"] = {"reasoning_effort": "no_think"}
    elif args.profile.startswith("glm53"):
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if stream:
        body["stream_options"] = {"include_usage": True}
    request = Request(
        args.url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=900) as response:
        raw = response.read().decode()
    if args.output:
        name = "long.sse" if stream else "short.json"
        (args.output / name).write_text(raw, encoding="utf-8")
    print(json.dumps(verify(raw, stream, expected), ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="gateway base URL without /v1")
    parser.add_argument(
        "--profile",
        required=True,
        choices=("hy4", "glm53", "step5", "glm53-flash-fp8", "glm53-flash-nvfp4", "dsv41-flash", "native"),
    )
    parser.add_argument("--model", required=True, help="served model ID")
    parser.add_argument("--output", type=Path, help="new directory for raw responses")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    probe(args, "What is 17 + 25? Return only the integer in digits.", "42", False)
    filler = "Ledger record: A blue bicycle was delivered to the depot.\n" * 800
    prompt = (
        filler
        + "The unique pickup code for the red suitcase is 73915.\n"
        + filler
        + "What is the red suitcase pickup code? Return only its five digits."
    )
    probe(args, prompt, "73915", True)


if __name__ == "__main__":
    main()
