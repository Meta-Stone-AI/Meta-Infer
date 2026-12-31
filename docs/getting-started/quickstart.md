# Preview a plan and inspect a serving image

[English](quickstart.md) · [简体中文](quickstart.zh-CN.md)

[Documentation](../README.md) · [Troubleshooting](troubleshooting.md)

## Prerequisites

| Requirement | Build / CPU Preview | GPU Serving (SM120 Profiles) |
| --- | --- | --- |
| **OS & Arch** | Linux `amd64` | Linux `amd64` |
| **Python** | 3.10+ | Inside container |
| **Container Runtime** | Docker Engine + Docker Buildx | + NVIDIA Container Toolkit |
| **Build Tools** | `make`, `bash`, `tar`, `curl`, `sha256sum`, `git` | — |
| **Hardware** | CPU only (no GPU/weights needed) | NVIDIA SM120 (tested with 84 GB GDDR7 per GPU over PCIe); RDMA/IB for multi-node PD |

## Preview on a CPU

Run these commands from the repository root with Python 3.10 or later. The example addresses are reserved for documentation. A preview does not contact the hosts or load weights.

```bash
python3 -m metainfer --model hy4 --role decode --host 192.0.2.12 \
  --interface eth0 --ib mlx5_0 --dry-run

python3 -m metainfer --model step5 --role router \
  --prefill-host 192.0.2.10 --decode-host 192.0.2.12 --dry-run
```

Check `model`, `role`, `argv` and `env` in each JSON result. The first command plans an HY4 decode worker. The second describes a Step5 router that forwards requests to separate prefill and decode nodes. Keep secrets out of preview arguments.

## Inspect the complete image

Use Linux amd64, Docker Buildx, Make, Bash, tar, curl and sha256sum. The first build fetches [pinned dependencies](dependencies.md). Building and listing profiles require no GPU.

```bash
make image
docker run --rm metainfer:all --list-models
```

Expect `native: true` and eight profiles with `packaged: true`. To check the image without loading a model, run `make verify` with the pinned base image still available locally.

## Choose a service

- For a single-GPU SGLang checkpoint, follow the [native example](../../README.md). Engine options after `--` require native routing.
- For an optimized model, select a [deployment topology](../assets/deployment-en.svg). The SM120 profiles require suitable hardware, local weights and one fresh container per role or replica. Replace the example addresses and network devices before starting workers.
- For [GLM-5.4 NVFP4](../deployment/serving.md#glm54), reserve two eight-GPU hosts for prefill and a third for decode. Check the available host memory on both prefill nodes before launch.
- Use `--check` inside the image to verify imports and argument parsing. Confirm actual generation with a short request and a streaming request before benchmarking.
