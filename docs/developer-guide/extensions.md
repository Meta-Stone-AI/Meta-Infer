# Add a model or engine

[English](extensions.md) · [简体中文](extensions.zh-CN.md)

[Documentation](../README.md)

## Register a profile

1. Follow the [model package guide](../../models/README.md). Create `models/<package>/`, declare `MODEL` or `MODELS` in `__init__.py`, and add one `profiles/<id>.json` file per variant. Choose a unique [profile ID](naming.md). The [registry](../../models/__init__.py) discovers packages automatically.
2. For [automatic detection](../../models/detection.py), declare a signature that distinguishes the architecture, dimensions, and quantization format. Add [tests](../../tests/test_detection.py) for supported, unknown, and conflicting metadata. Check that automatic routing still falls back to native serving.
3. Inspect `--dry-run` for every role, then [validate](validation.md) both the image and the live service. If the model needs a separate runtime or a compiled CUDA extension, review its [packaging stages](../reference/optimizations.md) and base image dependencies.

## Source layout

| Path | Responsibility |
|---|---|
| `metainfer/serving.py` | `serve_plan` converts a launch request into a plan. The engine and gateway handle HTTP and streaming. |
| `models/<package>` | Declare roles, KV row width, speculative decoding algorithm, and window size. Store deployment parameters in profiles. |
| `engine/sglang` | Translate profiles into commands and run preflight checks. The base image supplies SGLang. |
| `mi_runtime` | Configure the model, role, and isolated compilation caches for each process. Select model-specific operators. |
| `kernels` | Implement attention, MoE, communication, quantization, KV storage, and speculative decoding. [Operator links](../../patches/operators.json) map upstream entry points to shared implementations. |
| `patches/common` | Store shared patches. [HY4](../../models/hy4/patches) and [GLM-5.3](../../models/glm53/patches) own their model-specific patches. The build verifies input and output hashes. |

HY4 and GLM-5.3 share `/sgl-workspace/sglang/python/sglang` and one FlashInfer installation. The launcher sets `METAINFER_MODEL` and `METAINFER_ROLE` before `exec`. Imports select the implementation once per process. HY4 uses 432-byte KV rows and a DFLY block size of 5. GLM-5.3 uses 464-byte rows and three EAGLE steps with a window of 4. Each model uses separate CUDA build names and cache directories. After an upstream update, resolve file conflicts, update affected manifests, and retest prefill and decode for both models.

## Add an engine adapter

Implement `Adapter.plan` and `Adapter.check` under `engine/`. Register the adapter in `engine.select` and set the profile's `engine` field. The planner takes a request, a model contract, a profile, and a runtime description. It returns arguments, environment variables, and resource requirements. Start by injecting a test implementation through the `adapters` argument to `serve_plan`. Translate SGLang options for the new backend and integrate its tensor layouts, communication, graph capture, and scheduling. Some operators depend on SGLang internals. Validate numerics, long contexts, serving protocols, and latency targets before switching traffic.

The included engine adapter targets SGLang. HY4.1 Flash, DeepSeek and both GLM Flash profiles share a base installation. Each profile provides its own changed files and hashes.

## Test the four base profiles

```bash
IMAGE=metainfer:single-p1 bash tools/build_public.sh --base
docker run --rm metainfer:single-p1 --model dsv41-flash --trust-remote-code --dry-run
IMAGE=metainfer:single-p1 HOST_IP=192.0.2.10 bash examples/hy41_flash.sh prefill --dry-run
python3.12 -B -m unittest discover -s tests
```

HY4 and GLM-5.3 share framework files. HY4.1 Flash and DeepSeek V4.1 Flash use separate manifests for the same upstream revision. The launcher applies changes to the container's writable layer and preserves native FlashInfer paths and build options. Activate one model per container. Keep host code mounts away from the engine installation and create a new container to switch models. Review checkpoint code before enabling it.

Validate the role, page size, decode context parallelism (DCP), and KV row width before launch. See [KV cache layout](../reference/kv-cache-layout.md) for page tables, indexing, and transfers. The engine owns scheduling, cache state, and communication queues. An external executor can use `mi_runtime.cache.bind_writer` to write packed rows from a destination tensor, global slots, latent vectors, and RoPE data. This interface covers the main KV cache only.

```bash
docker run --rm --gpus 1 --network none -v "$PWD/tests/gpu:/test:ro" \
  --entrypoint /opt/sglang/bin/python3 metainfer:single-p1 /test/kv_writer.py
```

The test simulates four ranks in sequence on one GPU and compares complete rows byte for byte. Test cross-node transfers and end-to-end model quality separately.

## Test the GLM-5.4 runtime

Use `--all` or `--flash`. Replay the GLM-5.4 patches against the [separately pinned SGLang package](../getting-started/dependencies.md). Keep GLM-5.4 dependencies out of the shared engine path. Preview both prefill ranks, decode and the router with the [three-host example](../deployment/serving.md#glm54). Check each role in its own container. Then activate the other profiles and native SGLang in fresh containers from the same full image.

## Test both GLM Flash profiles

The [Flash profiles](../reference/glm53-flash.md) build in stages from the same public base. The serving image shares one engine. At startup the launcher verifies and applies the selected profile’s changes. Use a fresh container for each profile. To include Step5, build with `--all` and use `metainfer:all`.

```bash
bash tools/build_public.sh --flash

docker run --rm --gpus all metainfer:compat-p1 --model glm53-flash-fp8 \
  --numa 0,0,0,0,2,2,2,2 --check
```

Set NUMA values for the actual host topology. Verify build digests and argument parsing, load the weights, check responses, and run a regression test with a fixed workload.
