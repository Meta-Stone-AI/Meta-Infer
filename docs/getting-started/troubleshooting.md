# Troubleshooting & FAQ

[English](troubleshooting.md) · [简体中文](troubleshooting.zh-CN.md)

[Documentation](../README.md) · [Quickstart](quickstart.md) · [Serving Guide](../deployment/serving.md)

## Build & Image Issues

### `make image` fails on `COPY --exclude` or Buildx syntax
Meta-Infer uses Docker Buildx with a modern Dockerfile frontend. Ensure Docker Buildx is installed (`docker buildx version`) and your builder supports the Dockerfile `1.x` syntax. On older Docker daemons, upgrade Docker Engine / Buildx or enable BuildKit (`DOCKER_BUILDKIT=1`).

### Network failures or slow silent downloads when fetching pinned dependencies
The first `make image` downloads [pinned upstream archives](dependencies.md) (`preview.tar.gz` and `hpc.tar.gz`) on the host via `curl` before invoking Docker, and by default pulls the images pinned in `base.lock` and `models/glm54/base.lock`. Reserve space for both images, the build cache and the final image. Because `curl` runs silently, slow connections to GitHub can make `make image` appear paused for several minutes. In restricted or slow networks, export `HTTPS_PROXY` / `HTTP_PROXY` before running `make image`, or pre-download the archives listed in [dependencies](dependencies.md) and pass `METAINFER_STEP5_ARCHIVE` / `hpc.tar.gz` locally.

### `tools/build_context.py --check` fails after editing files
When you add, delete, or rename tracked files in Git, stage the changes (`git add -A`) and run `python3 -B tools/build_context.py --write` to refresh the build manifest.

## Startup & Routing Issues

### Model falls back to native SGLang instead of an optimized profile
By default, `--mode auto` inspects `<model-path>/config.json` to match a profile. Pass `--mode optimized` to fail fast with a diagnostic message if your checkpoint metadata does not match an optimized profile, or inspect the launch plan beforehand with `python3 -m metainfer --model <id> --role <role> --dry-run`.

### A worker requires custom checkpoint code
Workers for `dsv41-flash`, `step5`, `hy41-flash` and `glm54-nvfp4` require `--trust-remote-code`. Review the Python files inside your checkpoint directory first. The [GLM-5.4 example](../deployment/serving.md#glm54) passes this flag when you set `TRUST_REMOTE_CODE=1`.

### Multi-node PD workers cannot establish KV transfer
Verify that `--interface` matches the active host management NIC (for example, `eth0`) and `--ib` matches an active RDMA / InfiniBand HCA (for example, `mlx5_0`, check via `ibv_devinfo`). Ensure each role (Prefill, Decode, Router) runs in its own fresh container.

### GLM-5.4 prefill starts on only one host

Start both [prefill ranks](../deployment/serving.md#glm54) together. Set `PREFILL_HOST` to the rank 0 address on both hosts and `HOST_IP` to each host's own address. Check that rank 1 can reach rank 0 on port 30542. Each prefill host needs two distinct RDMA devices in `IB`, with the KV transfer device first and the NCCL device second.

## Performance & Hardware Checks

### Lower-than-expected throughput on dual-NUMA PCIe hosts
On 8-GPU PCIe servers without NVLink, cross-NUMA PCIe traffic adds significant latency. Always use the NUMA-aware topology emitted by `python3 -m metainfer --dry-run` (especially for dual 4-GPU replicas such as `glm53-flash-nvfp4`, where GPU 0–3 and GPU 4–7 are pinned to NUMA 0 and NUMA 1 respectively).

### Verify container imports before loading large weights
Before allocating multi-node GPUs or loading hundreds of gigabytes of weights, run `--check` inside the image to verify Python imports, operator bindings, and argument parsing.
