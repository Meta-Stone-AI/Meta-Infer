# Serve optimized models

[English](serving.md) · [简体中文](serving.zh-CN.md)

[Documentation](../README.md) · [Model packages](../../models/README.md) · [Validation and warmup](../developer-guide/validation.md)

[![Model detection, single-node serving, and disaggregated prefill and decode](../assets/deployment-en.svg)](../assets/deployment-en.svg)

[Architecture diagram in Chinese](../assets/deployment-zh.svg) · [Model selection and native fallback](routing.md)

For Step5, see the [two-node guide](step5.md). Run each Bash example separately. On each node, set `IMAGE` to a local image containing the profile and `WEIGHTS` to an absolute path with `config.json`, the tokenizer, and all weight files. Single-node examples reserve the specified GPUs. Use `--dry-run` to preview a plan or `--check` to validate the engine and arguments.

```bash
IMAGE=${IMAGE:-metainfer:all}
test -s "${WEIGHTS:?}/config.json"
common=(--rm --init --network host --ipc host --ulimit memlock=-1:-1
        -v "$WEIGHTS:/model:ro")
```

Use dedicated Linux hosts with the NVIDIA container runtime. These examples share the host network and IPC namespaces. Restrict access to trusted networks and configure gateway authentication. Check NUMA mappings with `nvidia-smi topo -m` and `lscpu`. Grant the container access to the specified CPUs and memory nodes. Standalone services listen on `127.0.0.1` by default. Override the address and port with `--host` and `--port`. Use `--model-path` to select a different checkpoint mount inside the container.

## GLM-5.3-Flash FP8

Run one service on eight GPUs. The default port is 30222. Both GLM Flash variants require eight NUMA entries.

```bash
docker run "${common[@]}" --gpus all --cap-add SYS_NICE "$IMAGE" \
  --model glm53-flash-fp8 --numa 0,0,0,0,2,2,2,2
```

## GLM-5.3-Flash NVFP4

Each container sees four GPUs. Docker isolates devices and `--replica` selects a port offset. Map each GPU group to the corresponding CPU and memory nodes. Budget host cache separately for each replica and check free memory per NUMA node. This example assumes nodes 0 and 1 on the first socket and 2 and 3 on the second, with about 252 GiB per node.

On one host with eight PCIe-connected SM120 GPUs, each rank used about 55 GB of KV and 41 GB of Mamba host memory. Binding all four ranks to one NUMA node exhausted memory. The example assigns two ranks per node. Reserve additional space for loading weights, pinned buffers, and worker processes.

```bash
docker run -d --name flash-a "${common[@]}" --cap-add SYS_NICE --cap-add IPC_LOCK \
  --gpus '"device=0,1,2,3"' "$IMAGE" --model glm53-flash-nvfp4 \
  --replica 0 --numa 0,0,1,1,0,0,1,1
docker run -d --name flash-b "${common[@]}" --cap-add SYS_NICE --cap-add IPC_LOCK \
  --gpus '"device=4,5,6,7"' "$IMAGE" --model glm53-flash-nvfp4 \
  --replica 1 --numa 2,2,3,3,2,2,3,3
```

Check ports 30590 and 30591 separately. Keep each session on the same replica when possible because replicas have separate KV pools.

## DeepSeek-V4.1-Flash

Review the checkpoint’s Python code before enabling it explicitly. The default port is 30169. Reserve enough host memory for the Engram table.

```bash
docker run "${common[@]}" --gpus all --cap-add SYS_NICE --cap-add IPC_LOCK \
  "$IMAGE" --model dsv41-flash --trust-remote-code
```

<a id="hy41-flash"></a>

## HY4.1 Flash NVFP4

The [single-node example](../../examples/hy41_flash.sh) starts two four-GPU workers and a CPU router on one host. Review the code in the `RadixArk/Hy4.1-flash-NVFP4` checkpoint before running the example. Both workers use `--trust-remote-code`. Set `IMAGE` to the exact local tag, such as `metainfer:1.0.0-oss-<sha12>`, where `<sha12>` is the first 12 characters of the build commit. Keep the previous tag available for rollback.

This profile requires DFly 2.1 and BF16 Engram. Both workers store their Engram shards in pinned CPU memory. Reserve at least 240 GiB of host RAM for these tables alone and allow unlimited locked memory. GPUs read selected rows directly. The earlier HY4 Flash checkpoint with `slot0` fusion is incompatible. Leave `dfly_block_size=8` in the original `config.json`. The deployment profile selects a five-position verification window (one anchor and four draft tokens). Both workers use FP8 KV caches. The defaults are `--context-length 1048576` per request and `--max-total-tokens 1050624` for the token pool shared across requests on each worker.

Run from the repository root. Replace the example address with a reachable private IPv4 address on this host. Use `nvidia-smi topo -m` and `ibdev2netdev` to choose two disjoint GPU groups, the network interface and the order of the two HCAs. Preview the [role settings](../reference/optimizations.md#hy41-flash-nvfp4) first. With `WEIGHTS` set, the dry run checks checkpoint metadata without allocating GPUs.

```bash
export IMAGE="metainfer:1.0.0-oss-${SHA12:?Set SHA12 to the build commit prefix}"
export WEIGHTS=/absolute/path/to/Hy4.1-flash-NVFP4
export HOST_IP=192.0.2.10 INTERFACE=bond0 IB=mlx5_0,mlx5_1
export PREFILL_GPUS=0,1,2,3 DECODE_GPUS=4,5,6,7
for role in prefill decode router; do
  bash examples/hy41_flash.sh "$role" --dry-run
done
```

Both workers use the same private address. Reserve ports 32151 for prefill, 32152 for decode and 32250 for KV bootstrap. Start both containers.

```bash
bash examples/hy41_flash.sh prefill
bash examples/hy41_flash.sh decode
```

Wait for both workers to load their weights. Check their health before starting the router. The script passes the same `HOST_IP` to `--prefill-host` and `--decode-host`. The router listens on loopback port 32153.

```bash
curl -fsS "http://$HOST_IP:32151/health" &&
curl -fsS "http://$HOST_IP:32152/health" &&
bash examples/hy41_flash.sh router
```

Once the router starts, check readiness and send a request. Confirm both workers handled the request in their logs. Follow the [shutdown procedure](#pd-shutdown) for `hy41-flash-router`, `hy41-flash-prefill` and `hy41-flash-decode`. Save the logs and remove the stopped containers before reusing the names.

```bash
curl -fsS http://127.0.0.1:32153/readyz &&
curl -fsS http://127.0.0.1:32153/v1/completions -H 'Content-Type: application/json' -d '{"model":"/model","prompt":"The capital of France is","max_tokens":16,"temperature":0}'
```

<a id="glm54"></a>

## GLM-5.4 NVFP4

The [three-host example](../../examples/glm54.sh) runs one distributed prefill group, one decode worker and a CPU router. Use the same image built with `--all` or `--flash` and the same [checkpoint](routing.md) on all three eight-GPU hosts. Each request shares a limit of 1,048,576 tokens between input and output. Concurrent requests compete for KV space.

| Stage | Host and local GPUs | Layers | Parallelism |
|---|---|---|---|
| First | P0, 0–3 | 26 | TP4, CP1 |
| Loop | P1, 0–7 | 28, executed twice | TP8, CP8 |
| Last | P0, 4–7 | 24 | TP4, CP1 |
| Decode | D, 0–7 | Full model | TP8, DCP4 |

Both prefill hosts use HiCache to store prefixes in pinned host memory. Plan for about 1 TiB of RAM per prefill host and verify free memory and locked-memory limits before starting. The loop stage has the larger host cache. Decode keeps prefixes in GPU memory. See [parallelism and cache reuse](../reference/optimizations.md#glm-54-nvfp4).

Run the following setup on each host from the repository root. Use reachable private addresses and the local interface and RDMA device names from `ibdev2netdev`. Check the GID index on every link. Each prefill host requires two distinct devices. Mooncake uses the first for KV transfer to decode and NCCL uses the second. Decode uses a single device. Review the checkpoint code before setting `TRUST_REMOTE_CODE=1`, which adds `--trust-remote-code` to worker commands.

```bash
export IMAGE="${IMAGE:-metainfer:all}" WEIGHTS=/absolute/path/to/GLM-5.4-NVFP4
export PREFILL_HOST=192.0.2.10 DECODE_HOST=192.0.2.12
export INTERFACE=bond0 GID_INDEX=3 TRUST_REMOTE_CODE=1
```

For an image loaded from an archive, set `IMAGE` to the tag printed by `docker load` on each host. Check that `docker image inspect "$IMAGE" --format '{{.Id}}'` returns the same ID on all three hosts.

Run only the line for the local host. Keep this shell open for the launch commands. P1 joins P0 using the same `PREFILL_HOST`.

```bash
# P0
export HOST_IP="$PREFILL_HOST" RANK=0 IB=mlx5_0,mlx5_1 ROLE=prefill
# P1
export HOST_IP=192.0.2.11 RANK=1 IB=mlx5_0,mlx5_1 ROLE=prefill
# D
export HOST_IP="$DECODE_HOST" IB=mlx5_0 ROLE=decode
```

Preview and check each worker before launch. Start P0 and P1 together to avoid a distributed initialization timeout. Reserve ports 30540 (HTTP), 30541 (KV bootstrap) and 30542 (prefill initialization) on P0, and 30540 (HTTP) on D.

```bash
bash examples/glm54.sh "$ROLE" --dry-run &&
bash examples/glm54.sh "$ROLE" --check &&
bash examples/glm54.sh "$ROLE"
```

After the workers load the weights, check both HTTP endpoints from P0 and start the router there. Override `HOST_IP` for the router only to bind to loopback on port 30452, also the default port for GLM-5.3. Choose a host with that port free.

```bash
curl -fsS "http://$PREFILL_HOST:30540/health" &&
curl -fsS "http://$DECODE_HOST:30540/health" &&
HOST_IP=127.0.0.1 bash examples/glm54.sh router --dry-run &&
HOST_IP=127.0.0.1 bash examples/glm54.sh router --check &&
HOST_IP=127.0.0.1 bash examples/glm54.sh router
```

On the router host, check that `/workers` lists one healthy prefill group and one healthy decode worker. The example mounts the checkpoint at `/model` and uses that path as the model ID. For a custom launch, use the ID returned by `/v1/models`.

```bash
curl -fsS http://127.0.0.1:30452/workers
curl -fsS http://127.0.0.1:30452/v1/models
curl -fsS http://127.0.0.1:30452/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"/model","messages":[{"role":"user","content":"What is 6 times 7? Reply with the number only."}],"temperature":0,"max_tokens":192}'
```

Check for `42` in `choices[0].message.content` and confirm that all three hosts handled the request. For a long prompt, count tokens after applying the chat template and reserve space for the output.

Follow the [shutdown procedure](#pd-shutdown) for `glm54-router`, `glm54-prefill-0`, `glm54-prefill-1` and `glm54-decode`. Allow time for locked memory to be released.

## GLM-5.3 NVFP4 and HY4 NVFP4

Two prefill nodes (P0 and P1) process one input together. A third node (D) generates tokens. Each node uses eight GPUs. Define `IMAGE`, `WEIGHTS`, and `common` on all three hosts. Replace the documentation addresses with reachable IPv4 addresses and set the local network and RDMA device names.

```bash
P0=192.0.2.10
P1=192.0.2.11
D=192.0.2.12
MODEL=hy4
IB=mlx5_0
# For GLM-5.3, replace the two settings above.
# MODEL=glm53
# IB=mlx5_0,mlx5_1,mlx5_2,mlx5_3

worker=(docker run "${common[@]}" --gpus all --device /dev/infiniband "$IMAGE"
        --model "$MODEL" --interface eth0 --ib "$IB" --gid-index 3)
```

Run the corresponding line on each host. Start both prefill nodes together before distributed initialization times out. Verify management connectivity, RDMA GIDs, HCA ports, routing, and MTUs. All four example HCAs need end-to-end connectivity. For a single working link, select the same verified HCA on all nodes, for example `IB=mlx5_0`, and add `-e NCCL_CROSS_NIC=0` before the Docker image name. HY4 matches NCCL to port 1 on each HCA. Mooncake advertises the address supplied through `--host`.

```bash
# P0
"${worker[@]}" --role prefill --host "$P0" --prefill-host "$P0" --rank 0
# P1
"${worker[@]}" --role prefill --host "$P1" --prefill-host "$P0" --rank 1
# D
"${worker[@]}" --role decode --host "$D"
```

| Profile | P0 HTTP | KV bootstrap | Prefill initialization | Decode HTTP | Gateway |
|---|---|---|---|---|---|
| `glm53` | 30114 | 30115 | 30116 | 30117 | Router 30452 |
| `hy4` | 31671 | 31672 | 31673 | 31674 | Router 31675 |

Start the gateway once both prefill and decode pass `/health`. Workers use fixed ports to match the gateway configuration. Distributed libraries may allocate additional dynamic ports.

### Built-in router

Run on P0 or any node that can reach both services. Reuse `MODEL`, `P0`, `D`, and `IMAGE`. The CPU router discovers worker roles and bootstrap ports. Explicit profiles require no router weight mount. GLM defaults to the container checkpoint path as its served model ID. If you change the worker path, pass the same `--model-path` to the router.

```bash
docker run --rm --init --network host -e NVIDIA_VISIBLE_DEVICES=void \
  "$IMAGE" --model "$MODEL" --role router --host 127.0.0.1 \
  --prefill-host "$P0" --decode-host "$D"
```

Check `/readyz` from the router host, then send a real request. Configure access controls before exposing the endpoint.

### Optional llm-d gateway for GLM-5.3

Existing llm-d installations can use this gateway. It shares a port with the built-in router, so start only one.

Run the [generator](../../examples/llmd.py) on P0 with Docker Compose and access to the three pinned images. The gateway pairs prefill and decode requests. Both workers use the same Meta-Infer image for inference. Set `--host` to P0’s address, reserve six consecutive internal ports, and choose a new output directory.

```bash
python3 examples/llmd.py --out ./llmd-run --host "$P0" --port 30452 \
  --internal-base 30460 --prefill "http://$P0:30114" --decode "http://$D:30117" \
  --bootstrap-port 30115
chmod 644 ./llmd-run/*.json
docker compose -p glm53 -f ./llmd-run/compose.json config --images
docker compose -p glm53 -f ./llmd-run/compose.json pull
docker compose -p glm53 -f ./llmd-run/compose.json up -d --pull never --no-build
```

Skip `pull` if the images are cached. Stop the gateway with `docker compose -p glm53 -f ./llmd-run/compose.json down`. Its health check covers only decode. Verify both services separately and test a streaming request.

## Verify requests

Set `URL` to the gateway or single-node endpoint. List models and send a short request. Run [warmup and long-context tests](../developer-guide/validation.md) only on an authorized, isolated service.

```bash
URL=http://127.0.0.1:30222
curl -fsS "$URL/health"
curl -fsS "$URL/v1/models"
MODEL_ID=$(curl -fsS "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
python3 -c 'import json,sys; print(json.dumps(dict(model=sys.argv[1],messages=[dict(role="user",content="What is 2+3?")],stream=True,max_tokens=64)))' "$MODEL_ID" |
  curl -fsSN -H 'Content-Type: application/json' --data-binary @- "$URL/v1/chat/completions"
```

Stop the background replicas with `docker stop flash-a flash-b`. Press Ctrl+C to stop foreground containers.

### Check cross-node prefill and decode

Use `/v1/chat/completions` with the native template to evaluate HY4 chat responses. For short answers, set `"chat_template_kwargs": {"reasoning_effort": "no_think"}`. Record the output limit and the number of responses that hit it. Report five-shot text completions separately because they use a different prompt format.

Run [serving_probe.py](../../tests/serving_probe.py) against an isolated test gateway that requires no authentication. The probe sends a short arithmetic question and a long streaming request. It checks the exact retrieval code embedded in repeated text and verifies stream completion. The probe may trigger compilation and use cache space. It leaves caches intact. Input length depends on the tokenizer. Check the token count in `usage` when available.

```bash
# Use the address above on the HY4 router host.
python3 tests/serving_probe.py --profile hy4 --url http://127.0.0.1:31675 \
  --model hy4-experts-nvfp4 --output ./hy4-check

# For the built-in GLM-5.3 router, use the deployed model ID.
python3 tests/serving_probe.py --profile glm53 --url http://127.0.0.1:30452 \
  --model /model --output ./glm53-check
```

Optionally pass a new directory to `--output` to preserve raw responses. Inspect both prefill logs and the decode log to confirm routing. These requests test basic functionality and one long input. Run [separate performance and quality tests](../developer-guide/validation.md).

<a id="pd-shutdown"></a>

## Shut down disaggregated workers

1. Stop admitting requests. Wait for streams, queues, and KV transfers to drain, then stop the router. Save logs for every role.
2. Send SIGTERM to all nodes in the same prefill group concurrently. The lead node broadcasts the exit request. Stopping a secondary node alone can leave it waiting for that broadcast. Stop decode after draining. Allow time to release communication resources and GPU memory. For example, run `docker stop --timeout 130 "$container"` on each host with its local container name.
3. Check exit codes, logs, and GPU memory. Preserve diagnostics for `Schedulers still alive`, premature peer disconnects, or exit code 137. Check `State.OOMKilled` and system logs before attributing exit 137 to memory exhaustion.

Upgrade and roll back the entire group together. Prefill versions may use incompatible shutdown protocols.
