# Compare local inference runs

[English](README.md) · [简体中文](README.zh-CN.md)

Use this diagnostic to investigate regressions and prefix reuse. The client sends synthetic requests sequentially. It leaves caches intact and does not isolate competing traffic. Small-sample medians cannot establish production throughput, concurrency, or SLO compliance. Run the examples from the repository root.

## Compare a baseline and a candidate

Start an isolated [local gateway](../docs/deployment/serving.md). The client accepts only loopback HTTP URLs with an explicit port and calls `/v1/chat/completions` directly, without proxies, credentials, or redirects. Substitute the actual model ID and port. The client requires Python 3.10+ and no additional packages.

```bash
client=benchmarks/serving/diagnose.py
output=benchmarks/results/raw
args=(--profile hy4 --model hy4-experts-nvfp4 --url http://127.0.0.1:31675 --repeats 3)
python3 -B "$client" run "${args[@]}" --label baseline --output "$output/a"

# Switch to the candidate. Keep the model, hardware, routing, and warmup identical.
python3 -B "$client" run "${args[@]}" --label candidate --output "$output/b"
python3 -B "$client" compare "$output/a" "$output/b"
```

Record the deployed image ID, GPU model, and topology with `--revision` and `--hardware`. Use `--config` to replace the [default configuration](configs/diagnostic.json). Command-line values for `--repeats`, `--records-per-side`, `--timeout-seconds`, and `--max-tokens` take precedence. Each socket operation defaults to a 900-second timeout. Generation defaults to 2,048 tokens for Step5 and 512 otherwise.

1. `control` checks that a short arithmetic question returns 42. Report this request separately because it may trigger warmup.
2. Each `fresh` request adds a new identifier to the [long prompt](workloads/retrieval.json) and asks for code 73915. The following `reuse` request changes only the question number. Both check the answer and stream termination. Three repetitions plus the control yield seven requests by default.
3. The labels describe request order. Either request may hit or miss the cache. The client records `usage.prompt_tokens_details.cached_tokens` or `usage.cached_tokens` when present. Missing values remain `null` and measured zeros remain zero. Record counts differ from token counts.
4. Each run generates a new seed by default. For identical requests, use the same `--seed` on both sides and isolate caches between runs. When seeds differ, compare actual input token counts.

Each request opens a new connection. `ttft_ms` measures time to the first visible non-whitespace content, excluding role fields, reasoning, and heartbeats. `elapsed_ms` ends at the final response line. Both include connection and transfer time.

## Inspect results

Choose a new output directory. `metadata.json` records arguments, workload, client digest, and seed. Each request produces `*.request.json`, a response body in `*.sse`, and line-by-line timings in `*.arrival_ms.json`. `samples.jsonl` stores samples and raw usage. `summary.json` lists valid samples, reported counts, and medians by phase. The client preserves partial results and exits nonzero on the first failure.

`compare` validates summaries against samples and rejects failed, incomplete, or mismatched runs. It reports the candidate median minus the baseline median for each phase, or `null` if either side lacks data. Review the metadata for differences in hardware, service revision, or warmup.

## Test individual operators

The wrapper resolves a local image tag to an image ID, runs the [GPU checks](../tests/gpu/run.sh), and preserves raw logs and exit codes. Use a dedicated host with the required GPUs and image.

```bash
IMAGE=metainfer:all bash benchmarks/kernels/run.sh hy4 benchmarks/results/raw/kernel-hy4
IMAGE=metainfer:all bash benchmarks/kernels/run.sh int8-all-reduce benchmarks/results/raw/kernel-ar
```

Git ignores runs under `benchmarks/results/` by default. Review logs and responses for sensitive content before sharing. To check the client and shell syntax offline, run the following commands.

```bash
python3 -B -m unittest discover -s tests -p test_benchmarks.py -v
```

Before comparing runs, the client reconstructs requests from each seed, replays SSE events and arrival times, and verifies ordering, answers, first visible content latency, elapsed time, and reported cache usage. Keep the complete output directories. Missing cache counts cannot establish a hit rate. These checks establish internal consistency only. A stream chunk may contain multiple tokens, so the timings cannot establish per-token intervals.
