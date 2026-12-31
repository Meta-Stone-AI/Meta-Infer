# Choose an optimized profile or native SGLang

[English](routing.md) · [简体中文](routing.zh-CN.md)

[Documentation](../README.md) · [Build an image](../getting-started/build.md) · [Deployment settings](serving.md) · [Validation](../developer-guide/validation.md)

Images built from `docker/Dockerfile.base`, including the Step5 and Flash variants, include a native runtime. The legacy five-runtime image does not. Inspect the installed runtimes before deploying.

```bash
IMAGE=metainfer:all
docker run --rm "$IMAGE" --list-models
```

`native` indicates that the native file inventory exists. For each optimized model, `profile` indicates a configuration file and `packaged` indicates both a configuration and a runtime directory. Activation verifies the files. A source checkout alone cannot confirm what an image contains.

## Run a local model

Set `WEIGHTS` to the host checkpoint directory. This example uses a single-GPU model without a Meta-Infer profile. Preview the selection first, then start the service with its port published only on loopback.

```bash
IMAGE=metainfer:all
mount=(-v "${WEIGHTS:?}:/model:ro")
docker run --rm "${mount[@]}" "$IMAGE" --model-path /model --dry-run
docker run --rm --gpus 1 --shm-size 4g -p 127.0.0.1:30000:30000 "${mount[@]}" \
  "$IMAGE" --mode auto --model-path /model --host 0.0.0.0 --port 30000 -- --tp-size 1
```

Only the native engine receives arguments after `--`. Order and duplicates are preserved. Put launcher options, including the model path and code trust flag, before the separator. Keep secrets out of previews because the plan prints the command line. SGLang may access the network when resolving model IDs. For offline deployments, mount a complete checkpoint and enable offline mode.

## Selection rules

| Option or condition | Behavior |
|---|---|
| Default or `--mode auto` | Read local `config.json`. Use a unique match or fall back to native SGLang. |
| Registered profile such as `--model hy4` | Select this profile explicitly and honor its role, device, and network options. |
| `--mode optimized` | Require a match. Unknown models fail. |
| `--mode native` | Skip detection. Cannot be combined with `--model`. |
| A matched profile has missing components, conflicting arguments, or incompatible hardware | Fail with diagnostics. Correct the configuration or image. For a native comparison, start another container in native mode. |

Detection reads JSON without executing checkpoint code. It checks architecture or `model_type`, text layer count, hidden size where applicable, and weight quantization. Directory names and KV formats do not determine the profile. Missing metadata allows native fallback. Malformed JSON fails in auto mode. Review the [matching rules](../../models/detection.py) for other checkpoint versions of the same architecture. Explicit selection rejects known conflicts. Most profiles tolerate missing fields. HY4.1 Flash requires full signature metadata even with explicit selection because older checkpoints share the same architecture. Pass `--trust-remote-code` explicitly for profiles that require reviewed checkpoint code.

GLM-5.3 and [GLM-5.4 NVFP4](serving.md#glm54) share the same layer count and hidden size. GLM-5.4 therefore requires the [checkpoint signature](../../models/README.md) and loop structure in `text_config` even with explicit selection. The profile expects `loop_prelude_layers=26`, `loop_layers=28`, `loop_cycles=2` and `loop_coda_layers=24`. Use `--model glm54-nvfp4` for the router. Review the checkpoint code before passing `--trust-remote-code` to the workers.

Specify the deployment topology separately. Multi-node deployments require roles, addresses, network interfaces, and HCAs. GLM Flash requires NUMA mappings. Routers use an explicit profile without reading weights. Preview the HY4 decode plan and native arguments for the same checkpoint below. Native support depends on the pinned base.

```bash
IMAGE=metainfer:all
mount=(-v "${WEIGHTS:?}:/model:ro")
docker run --rm "${mount[@]}" "$IMAGE" --mode optimized --role decode \
  --host 192.0.2.12 --interface eth0 --ib mlx5_0 --dry-run
docker run --rm "${mount[@]}" "$IMAGE" --mode native --dry-run -- --tp-size 8
```

## Verify the selected runtime

- `--dry-run` prints the mode, model, selection reason, arguments, and environment settings without using a GPU. `--check` activates the runtime inside the container and imports the engine to parse arguments. It skips weight loading and hardware checks.
- Before launching an optimized worker, a subprocess uses the target interpreter to check the visible GPU count, SM120 capability, network interface, RDMA devices, and NUMA nodes. Check memory capacity and connectivity separately. Native SGLang checks its own device requirements.
- Activate one runtime per container. Native startup verifies paths affected by optimized profiles, isolates compilation caches, and clears model-specific environment variables. Optimized startup modifies only the container’s writable layer. Recreate the container after activation failure. Never share engine installations or activation directories across containers.
- The startup log identifies the selected `runtime`. To confirm a specific kernel ran, inspect request traces. Check architecture, weight format, parallelism, and hardware support against the pinned upstream version and the selected profile.
