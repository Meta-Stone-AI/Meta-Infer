# DeepSeek V4.1 Flash on eight GPUs

[English](deepseek-v41-flash.md) · [简体中文](deepseek-v41-flash.zh-CN.md)

[Documentation](../README.md)

This profile supports text inference on a single host with eight SM120 GPUs. Check argument parsing, numerical accuracy across all eight GPUs, long-context retrieval and end-to-end performance on your hardware. For comparisons, use a fixed baseline image and the same weights and inputs.

## Build and select the model

The unified image shares the public SGLang base at commit `168f85b3` and FlashInfer 0.7.4 with HY4 and GLM-5.3. The build verifies the DeepSeek manifest targets against the original installation and packages only the changes. Startup activates the files in the container's writable layer and retains the upstream FlashInfer JIT implementation. Run one model per container. Never share writable SGLang or FlashInfer directories between containers.

The [adapter](../../models/deepseek/__init__.py) copies the [model profile](../../models/deepseek/profiles/dsv41-flash.json) and preserves TP8, PP1, interleaved CP8, EP4 and DSPARK. Five draft tokens and one anchor form the six-token verification window.

- Reserve host memory for the table selected by `--engram-config '{"placement":"cpu"}'`.
- Attention data parallelism is 1, so the adapter removes `--enable-dp-lm-head`. The base has no equivalent to the legacy vision replay setting. Multimodal inference remains unverified.
- DeepSeek keeps the upstream layouts for its distinct cache pools. Leave the HY4 and GLM KV row widths unset.

## Scheduling and verification

The unified profile uses longest-prefix matching, a static memory fraction of 0.70 and a sliding-window token ratio of 1/48. On SM120 with TP8, CP8 and EP4, DSpark uses a single verification graph per batch size with full candidate filtering. This keeps the sharded indexer active and leaves room for the CUTLASS MoE workspace during 32K prefill. A single-token request warms up the health check. The scheduler allows up to eight decode steps between large prefill batches. It skips additional queue delays by default to reduce time to first token for short queues.

On eligible eight-GPU SM120 nodes, prefill reuses candidate indices across layers, shards Engram lookups and captures layer segments in CUDA graphs. Greedy decoding selects candidates across vocabulary shards. Sampling retains temperature and probability corrections. Test both paths and check cache counts alongside generated answers.

## Attention and replay

With `--enable-cp-decode-attn-tp`, decode shards `wq_b` across the output dimension and `wo_b` across the input dimension. FlashInfer needs matching MXFP8 scale shards. The [sharding patch](../../models/deepseek/patches/cp_decode_attn_tp.py.patch) splits the table into blocks of 128 rows with four scale bytes per row. It caches decode shards and restores the full scale table on return to prefill. Each shard must have a multiple of 128 weight rows and columns. Use the [single-GPU diagnostic](../../tests/gpu/check_ds_scales.py) to check both directions.

The positional encoding table and the request table reserve the same internal length so DSPARK can prepare verification near the context limit. The user-visible context length and YaRN parameters stay unchanged.

With bounded sliding-window replay, late prefill processes only request tails. Each CP rank selects and pads its own token IDs, then gathers them in the same rank order as the expert inputs. This keeps routing IDs aligned with score rows even when a partial quantization block takes the upstream path.

## Expert communication

The [manifest](../../models/deepseek/patches/manifest.json) pins input, patch and output hashes. The base no longer includes `communicator_dsa_cp.py`. Instead, `MoeRowTransport` manages CP shards. At the CUDA layer boundary the implementation combines shared and routed expert outputs and checks the row count.

- For eligible 128-row blocks, each rank quantizes locally and gathers MXFP8 data, scales and routing results in rank order. Shared and routed experts reuse the same quantized input. The gate preserves global matrix shape and row positions. Draft layers and partial blocks use the native path and log the reason.
- MoE outputs use FP8 ReduceScatter in groups of 128 elements with FP32 accumulation. Large AllReduce operations first reduce shards, then requantize and gather them. Small tensors, incompatible layouts and graph capture use native collectives. Standalone FP8 AllGather is disabled. Measure quantization error against the previous release and native execution.
- Unknown expert implementations, invalid parallel settings and verification failures raise errors. An in-flight communication failure does not trigger a retry with another collective. Check logs for `DSV41 CP MXFP8 engaged`, `CP RS FP8 engaged` and `CP AR FP8 engaged`. Investigate missing markers separately.

## Validate the deployment

Run from the repository root. Set the path to an unmodified upstream package to include the patch installation test.

```bash
METAINFER_DSV41_SOURCE_DIR=/path/to/sglang/python/sglang \
  python3.12 -B -m unittest discover -s tests -p test_deepseek.py -v
METAINFER_USE_UNIFIED_RUNTIME=1 python3.12 -B -m metainfer --model dsv41-flash --trust-remote-code --dry-run
```

Mount reviewed local weights and model code, including the bundled DSPARK draft or a `dspark/` subdirectory. Use `--trust-remote-code` only with trusted checkpoints. The argument and import check runs without loading the full weights.

```bash
export IMAGE=metainfer:single-p1
bash tools/build_public.sh --base
common=(--rm --init --network host --ipc host --gpus all --ulimit memlock=-1:-1
        --cap-add SYS_NICE --cap-add IPC_LOCK -v "${WEIGHTS:?}:/model:ro")
docker run "${common[@]}" --entrypoint /opt/sglang/bin/python3 \
  -v "$PWD/tools/deepseek_verify.py:/app/deepseek_verify.py:ro" \
  "${IMAGE:?}" /app/deepseek_verify.py --trust-remote-code
docker run "${common[@]}" "$IMAGE" --model dsv41-flash --trust-remote-code
```

The default endpoint is `127.0.0.1:30169`. Keep checkpoints, inputs and parallel settings fixed. Evaluate math, code, tool use and long-context retrieval, then check CP tail blocks and prefix reuse. For full 128-row blocks, compare routing, scales and expert outputs on every rank. Record quantized communication errors separately. For both cold caches and high prefix reuse, report time to first token, time per output token, throughput, acceptance rate and GPU memory by scenario.
