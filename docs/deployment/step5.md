# Deploy Step5 on two nodes

[English](step5.md) · [简体中文](step5.zh-CN.md)

[Documentation](../README.md) · [Role configuration](../../models/step5/profiles/step5.json) · [Artifact manifest](../../models/step5/files.json)

Use one node for prefill and another for decode, each with eight SM120 GPUs. Run the CPU router on either node using the same image.

## Build the image

```bash
bash tools/build_public.sh --all
docker run --rm metainfer:all --list-models
```

The [builder](../../models/step5/build.py) applies the [Step5 patches](../../models/step5/source/patches.json) on top of SGLang v1.0.0 and the shared prefill and decode runtime. The [pinned preview](https://github.com/sgl-project/sglang/tree/dfcafb2d952b6472d62626b13f94bc7c4b482841) supplies missing files only. The build rejects preview files that would overwrite existing files in either layer.

The [CUDA stage](../../models/step5/source/Dockerfile) compiles seven shared libraries. `expert-location.json` sets the prefill expert order. `step5_placement.json` assigns expert replicas across eight decode ranks for 88 MoE layers. The build checks the [SHA-256 digests](../../models/step5/files.json) of 195 Python files, seven libraries, and two expert configurations. Missing or mismatched files stop the build.

These examples use the full image. For just the base profiles and Step5, build with `--step5` and use `metainfer:with-step5`. Each role applies its changes to its own container’s writable layer at startup.

## Preview the launch plan

Review the checkpoint code before passing `--trust-remote-code`. Replace the example addresses, network interface, and ordered list of four HCAs with the settings for each node.

```bash
network=(--interface eth0 --ib mlx5_0,mlx5_1,mlx5_2,mlx5_3)
python3 -m metainfer --model step5 --role prefill --host 192.0.2.11 \
  "${network[@]}" --trust-remote-code --dry-run
python3 -m metainfer --model step5 --role decode --host 192.0.2.12 \
  "${network[@]}" --trust-remote-code --dry-run
```

On each node, set `WEIGHTS`, `ROLE` (`prefill` or `decode`), `HOST`, and the `network` array shown above. Use `--check` to validate imports and arguments. To start the worker, replace `--rm` with `-d` and remove `--check`. Keep the containers for log inspection after shutdown. Restrict network access to trusted hosts.

```bash
docker run --rm --init --name "step5-${ROLE:?}" --gpus all --network host --ipc host --ulimit memlock=-1:-1 \
  --device /dev/infiniband --cap-add SYS_NICE \
  -v "${WEIGHTS:?}:/model:ro" metainfer:all \
  --model step5 --role "${ROLE:?}" --host "${HOST:?}" "${network[@]}" \
  --trust-remote-code --check
```

| Role | Parallelism | HCA indices for GPUs 0–7 | HTTP port |
|---|---|---|---|
| Prefill | TP4, PP2, EP4 | 0 1 2 3 0 1 2 3 | 29821 |
| Decode | TP8, PP1, EP8 | 0 0 1 1 2 2 3 3 | 29822 |

Both workers use bootstrap port 29823, a page size of 64, and an EAGLE draft window of four. The prefill worker precompiles selection and top-k kernels in a subprocess to reduce compilation delays on the first long requests. To measure the effect, pass `-e METAINFER_STEP5_ENABLE_SELECTION_PRECOMPILE=0` to disable precompilation.

## Start the router and verify requests

Wait for both workers to pass `/health`. Start the CPU router with the same image and both worker addresses. It listens on loopback by default. Only the workers need read-only weight mounts.

```bash
docker run -d --name step5-router --init --network host -e NVIDIA_VISIBLE_DEVICES=void \
  metainfer:all --model step5 --role router --host 127.0.0.1 \
  --prefill-host 192.0.2.11 --decode-host 192.0.2.12

curl -fsS http://127.0.0.1:29800/readyz
python3 tests/serving_probe.py --profile step5 --model step5 \
  --url http://127.0.0.1:29800 --output ./step5-check
```

Startup checks and functional requests do not measure steady-state throughput. For the default CP4 setup, run this script on the router host before sending concurrent traffic. It warms up prefill CUDA graphs with 12 sequential requests of different lengths, checking each four-token response and finish reason. Record first-run compilation time separately from benchmark measurements.

```bash
python3 models/step5/warmup.py --base-url http://127.0.0.1:29800
```

Mixed batches fall back to eager execution for uncaptured graphs. Once a single request captures a graph, concurrent requests can reuse it.

## Pipeline and decode capacity

Prefill splits the 92 layers into stages of 52 and 40 layers with an asynchronous batch depth of one. A full 9,856-token chunk assigns 2,464 rows to each of four CP ranks. For supported shapes and data types, the worker packs routing metadata and overlaps Q6 reduce-scatter with shared expert computation.

Decode captures CUDA graphs for 1 to 26 concurrent sequences. With four verification positions per sequence, the largest verification batch has 104 rows. The limit of 26 applies to running decode requests. End-to-end benchmark concurrency also includes requests in the queue and in prefill.

## Reuse long prefixes

Prefill caches FP8 conversions for two layers by default. If a nonempty batch has at most one eighth of a chunk left, the scheduler defers the next request to avoid processing a long page table for a short fragment.

In heterogeneous deployments, decode can reuse the full-attention KV prefix before the sliding window when it reallocates the entire window and receives fresh window data from prefill. Other paths still validate the sliding-window cache. To test reuse, ask different questions concurrently about the same long document. Check answers, prefix lengths, and prefill `transfer_total`. Cache hits alone cannot establish transfer volume.

## Drain and stop the service

Follow the [shutdown procedure](serving.md#pd-shutdown). Stop incoming traffic, wait for responses and KV transfers to finish, then stop the router and workers.

```bash
# Run on the router host.
docker stop --timeout 130 step5-router
# Run on the corresponding worker hosts.
docker stop --timeout 130 step5-prefill
docker stop --timeout 130 step5-decode
```

The prefill parent waits for all four default HTTP workers to confirm the drain, then sends one shutdown request. Eight schedulers share a 60-second deadline to release captured feed-forward and projection graphs, host caches, and communication resources. The detokenizer confirms cleanup. Look for `Step5 prefill graphs released` on each GPU and `Step5 schedulers joined`, `Step5 detokenizer cleanup confirmed`, and `Step5 router closed` in the parent logs.

Decode releases main and draft CUDA graphs before destroying communication groups. Check for eight `Step5 decode graphs released` messages and inspect the container exit status. If you see `Step5 shutdown incomplete` or `Schedulers still alive`, preserve the logs and check exit codes and GPU memory use.
