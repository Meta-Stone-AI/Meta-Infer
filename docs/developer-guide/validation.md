# Validate a deployment

[English](validation.md) · [简体中文](validation.zh-CN.md)

[Documentation](../README.md) · [Serving guide](../deployment/serving.md) · [Implementation index](../reference/optimizations.md)

Run the checks in order. Report the scope of each result.

| Check | What it verifies | What remains |
|---|---|---|
| CPU tests | Argument combinations, patch chains, hashes, example scripts, and llm-d configuration | Base image and native dependencies |
| Image build | Digests of the files included in the build | Devices, drivers, and live imports |
| `--check` | SGLang or the router imports successfully and its parser accepts the command | Model configuration, dynamic defaults, JIT, memory, RDMA, and generation |
| GPU operators and sampled weights | Dispatch, numerical error, and timing for selected inputs | Other layers, other inputs, and complete requests |
| Cluster regression | Correctness and service objectives on the tested topology and workload | Other deployments and workloads |

## 1. Run CPU and image checks

```bash
bash tests/cpu.sh
IMAGE=metainfer:all bash tests/all.sh
IMAGE=metainfer:all bash tests/smoke.sh
```

The CPU suite reports tests skipped because upstream sources are missing. Prepare the [offline replay inputs](../getting-started/dependencies.md) and run `bash tests/cpu.sh --full` to require every test.

[all.sh](../../tests/all.sh) runs without weights or a live server. First, [native.sh](../../tests/native.sh) compares SGLang and FlashInfer files and symlinks after native activation with the image in `base.lock`, ignoring Python bytecode. Have both images available locally. The suite activates each of the eight profiles in a fresh container, verifies both GLM Flash manifests and all 204 Step5 artifacts, and exercises the Step5 replica plan and slot layout. Missing files, gaps, or duplicate slots fail verification. Then use the [routing examples](../deployment/routing.md) to compare regular responses and streaming termination on the same unrecognized checkpoint.

[smoke.sh](../../tests/smoke.sh) tests worker and router commands in separate containers using documentation addresses and disabled networking. Use the full image. For live multi-node requests, see [serving](../deployment/serving.md) and [Step5](../deployment/step5.md).

## 2. Test GPU operators

The [GPU runner](../../tests/gpu/run.sh) exercises packaged operators with synthetic inputs on one node. Docker must support `--runtime nvidia`. Select free devices with `GPUS`, for example `GPUS='"device=0,1,2,3"'`. The default GPU count equals the rank count. Run one test at a time and review the final output.

```bash
export IMAGE=metainfer:all
bash tests/gpu/run.sh glm53
bash tests/gpu/run.sh int8-all-reduce
bash tests/gpu/run.sh hy4
bash tests/gpu/run.sh glm53-flash-fp8
bash tests/gpu/run.sh glm53-flash-nvfp4
bash tests/gpu/run.sh dsv41-scales
bash tests/gpu/run.sh dsv41-flash
bash tests/gpu/run.sh int6-vs-fp8
```

| Test | GPUs | Reference and measurements |
|---|---|---|
| INT8 all-reduce | 2 | Verify the compiled extension, pybind11 and PyTorch registrations for six variants. Compare each result with FP32 reduction. Relative L2 error must be below 0.02. |
| GLM-5.3 | 1 | Compare FP8 quantization and concatenation with NVFP4 packing on identical BF16 inputs. Check `eager_wall`, reconstruction error, and identical RoPE bytes. Graph mode is diagnostic. |
| HY4 | 1 | Compare separate activation and quantization with the fused operator. Encodings and scales must match bit for bit. |
| Flash FP8 / NVFP4 | 8 / 4 | Compare the packaged implementation with NCCL BF16 reduce-scatter on the same inputs. Check the exchanged shapes and byte counts to detect fallback. |
| DeepSeek scales | 1 | Check eight logical shards for each of two projections. |
| DeepSeek communication | 8 | Compare BF16 with grouped FP8 reduction across CP ranks. Reject unexpected fallback. |

[`dsv41-scales`](../../tests/gpu/check_ds_scales.py) simulates the two projections on one SM120 GPU using synthetic weights. Check reordered FlashInfer bytes, matrix products, prefill restoration, and CUDA Graph replay. Verify eight-GPU communication and the full model separately.

`int6-vs-fp8` compares BF16, FP8, and INT6 in the four-GPU NVFP4 runtime. It checks the dispatcher's source, closure, and constants, then removes two INT6 row-count conditions in a private in-memory copy to exercise FP8 fallback. Installed modules stay intact. The default 30 rounds run each ordering five times. Compare error against BF16 and timing against FP8. The check rejects unsupported dispatcher versions.

After reviewing the HY4 checkpoint code, run this four-GPU test. It loads actual projection weights for selected layers, enables custom tokenizer code, and tests fault isolation after a simulated transfer failure. Verify cross-node RDMA separately.

```bash
WEIGHTS=/path/to/Hy4-NVFP4 bash tests/gpu/run.sh hy4-weights
```

### Compare sparse MLA implementations

Use one SM120 GPU and the image pinned in [base.lock](../../base.lock). Set `BASELINE` to the absolute path of the comparison checkout. The [test](../../tests/gpu/sparse_mla_prefill.py) expects both checkouts to provide the paged and tensor APIs in `models/glm53/patches/sglang/kernels/ops/attention/sparse_mla_prefill_sm120.py`. Mount both directories read-only. No weights are required.

```bash
export BASELINE=/path/to/previous-checkout
docker run --rm --network none --gpus 1 \
  -v "$PWD:/candidate:ro" -v "$BASELINE:/baseline:ro" \
  --entrypoint /opt/sglang/bin/python3 "$(cat base.lock)" \
  -B /candidate/tests/gpu/sparse_mla_prefill.py --baseline /baseline
```

Each interface runs four cases covering constant values, random values, and variable-length indices. Expect eight dispatches and four intentional fallbacks per version, with bitwise identical results across versions. To test only the candidate, omit the baseline mount and `--baseline /baseline`. This test uses 656-byte input rows. See [KV writer checks](extensions.md) for 432- and 464-byte rows.

## 3. Load weights and test the service

1. Reserve GPUs, host memory, and RDMA resources following the [serving guide](../deployment/serving.md). Record image ID, driver, checkpoint hashes, each container's `--dry-run` output, and service logs. Check sharding, layer placement, available KV slots, and fallbacks.
2. Test `/health`, the model list, a short request, and streaming. Then verify multi-turn requests, long-context retrieval, termination, and token counts. Check both TP4 replica ports independently. For disaggregated serving, check prefill and decode separately and confirm KV transfer through the router.
3. Warm up an isolated service with no live traffic. HY4 sends two long prompts in sequence to test a fresh prefix after compilation. **The DeepSeek script clears the KV cache.** Never run it against an instance serving users.

```bash
python3 tools/warmup_hy4.py --base-url http://127.0.0.1:31675
python3 tools/warmup_deepseek.py --url http://127.0.0.1:30169
```

For [GLM-5.4 NVFP4](../deployment/serving.md#glm54), collect logs from both prefill ranks and decode. Verify the 4/8/4 GPU stage split, both passes through the loop stage, NVFP4 KV transfer and prefill host-cache allocation. Compare a cold prompt with a second request sharing its prefix. Check long-input retrieval and output quality before measuring throughput. Retest GLM-5.3 with its original settings and verify native package paths in a separate container.

## 4. Compare performance

Fix the checkpoint, hardware, versions, input and output lengths, and concurrency. Measure cold KV, warm KV, and first compilation separately. Alternate multiple runs on the same base with only the target optimization toggled. Keep dispatch counts and quality differences. Run a separate end-to-end comparison with upstream SGLang and document unsupported topologies.

Report time to first token, time per output token, output throughput, error rate, cache hits, and the highest concurrency meeting the latency objective. Include median and tail latency and retain failed cases. Check accuracy and end-to-end serving before using operator results to select production settings.

## Check Prometheus on GLM-5.3 and HY4

When metrics are enabled, a separate Python process renders `/metrics` on demand to keep multiprocess collection off the HTTP event loop. Both processes need read access to the same Prometheus multiprocess directory. Budget for the additional process, pipes, and memory. Inspect HTTP 503 responses and server logs if rendering fails. Test disconnects, helper exit, restart, and shutdown before comparing streaming latency with and without scraping.

Run the checks in separate temporary containers from the unified image built from this checkout. Set `IMAGE` to the verified image ID. No GPU or weights are required.

```bash
set -eu
for model in glm53 hy4; do
  docker run --rm --pull never --network none --runtime runc \
    -v "$PWD/tests/metrics:/checks:ro" --entrypoint bash "${IMAGE:?}" -ec '
      cd /app
      /usr/bin/python3 -B -c "import sys; from metainfer.__main__ import activate; activate(sys.argv[1])" "$1"
      export METAINFER_MODEL="$1" METAINFER_ROLE=decode PYTHONPATH=/app:/sgl-workspace/sglang/python
      case "$1" in
        glm53) export METAINFER_KV_ROW_BYTES=464 ;;
        hy4) export METAINFER_KV_ROW_BYTES=432 ;;
      esac
      cd /checks
      python3 -B check_disconnect.py
      python3 -B -m pytest -p no:cacheprovider -q check_prometheus.py
    ' _ "$model"
done
```

These tests cover response content, disconnects, timeouts, and cleanup. Measure generation latency and throughput separately.
