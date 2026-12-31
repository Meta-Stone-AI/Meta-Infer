# Dependencies and offline testing

[English](dependencies.md) · [简体中文](dependencies.zh-CN.md)

[Documentation](../README.md) · [Build an image](build.md) · [Validation](../developer-guide/validation.md) · [Contributing](../../CONTRIBUTING.md)

## Requirements

| Task | Requirements |
|---|---|
| Preview a launch plan | Python 3.10+ and a readable `config.json` when inspecting local weights |
| CPU tests | Bash, patch, Python 3.10+. Use Python 3.12 to match the image. Basic tests run without Docker, GPUs, PyTorch, or weights. |
| Build a unified image | Linux amd64, Python 3.10+, Docker Buildx with a Dockerfile frontend supporting [COPY --exclude](https://docs.docker.com/reference/dockerfile/#copy---exclude) (1.19+), Bash, tar, curl, sha256sum, and Git for checkouts. Reserve space for base images, the BuildKit cache, and the final image. |
| Run an optimized profile | Compatible NVIDIA driver, NVIDIA Container Toolkit, SM120 GPUs, and matching weights. Check GPU and host memory, NUMA, RDMA, and gateway settings in the [deployment guide](../deployment/serving.md). |
| Run other models | The pinned native SGLang version determines architecture, quantization, device, and memory requirements. |

Make targets require Make. Build scripts invoke helpers with `python3`. Check its version before building. For linting, formatting, and the documentation site, install [development dependencies](../../requirements-dev.txt) using the [contribution guide](../../CONTRIBUTING.md). Launch previews and basic CPU tests use only the Python standard library.

## Pinned inputs

The table lists key external inputs for `bash tools/build_public.sh --all`. Smaller builds skip unselected extensions. Review upstream terms and [NOTICE](../../NOTICE) when updating dependencies. Base image digests pin transitive dependencies. Consult a full software bill of materials for an exhaustive inventory.

| Source | Version and verification | Purpose |
|---|---|---|
| SGLang and FlashInfer | [base.lock](../../base.lock), SGLang v1.0.0 `168f85b3`, FlashInfer 0.7.4 | Shared base, native runtime and Step5 CUDA compiler |
| SGLang for GLM-5.4 | [Model lock](../../models/glm54/base.lock), `lmsysorg/sglang:glm-5.4` pinned by Linux amd64 digest, FlashInfer 0.7.8 | GLM-5.4 runtime and router in `--all` and `--flash` |
| Tencent hpc-ops | [build_unified.sh](../../tools/build_unified.sh), commit `cb438203` and archive SHA-256 | HY4 IHC operator |
| SGLang Step5 preview | [fetch.sh](../../models/step5/fetch.sh), commit `dfcafb2d` and archive SHA-256 | [Step5 source and worker patches](../deployment/step5.md) |
| llm-d and Envoy | Three image digests in [llmd.py](../../examples/llmd.py) | Optional GLM-5.3 gateway. The built-in router needs none of these images. |

## Prepare an offline build

1. Cache the [base image](../../base.lock) on the build host and in the active Docker builder. For `--all` and `--flash`, also cache the [GLM-5.4 image](../../models/glm54/base.lock) for local extraction or supply `METAINFER_GLM54_RUNTIME_DIR` as described below. Verify digests and retain the images for `make verify`.
2. Place the pinned hpc-ops archive at `hpc.tar.gz` in the repository root. For `--step5` or `--all`, set `METAINFER_STEP5_ARCHIVE` to the absolute path of the original Step5 tarball.
3. Run these checks at the repository root. Supply any missing inputs before building. The normal build attempts to fetch missing files. Disabling network access during Docker build steps still allows base image resolution.

```bash
(
set -eu
docker image inspect "$(cat base.lock)" >/dev/null
if [[ -n ${METAINFER_GLM54_RUNTIME_DIR:-} ]]; then
    test -d "$METAINFER_GLM54_RUNTIME_DIR/sglang"
    test -d "$METAINFER_GLM54_RUNTIME_DIR/site-packages"
    test -x "$METAINFER_GLM54_RUNTIME_DIR/bin/sgl-router"
else
    docker image inspect "$(cat models/glm54/base.lock)" >/dev/null
fi
echo "155fb10630cab35314135dbefb2cccf82b73da3f08e78cfb696cd48131d6e1d9  hpc.tar.gz" | sha256sum -c -
echo "671b0478395aa2dd81a663df398040eb44acfb341ef366cc2b8fc2ddcf6ecee0  ${METAINFER_STEP5_ARCHIVE:?}" | sha256sum -c -
python3 -B tools/build_context.py --check
)
```

These checks cover the full image. Smaller builds need only their selected inputs. Repacking an archive changes its digest. The test directories below are optional for `make image`.

By default, the build extracts the GLM-5.4 inputs with Docker. For a pre-extracted copy, set `METAINFER_GLM54_RUNTIME_DIR` to an absolute directory containing `sglang/`, `site-packages/` and `bin/sgl-router` from the pinned image. The build checks [input digests](../../models/glm54/inputs.lock). Use the `sglang/` subdirectory alone for `METAINFER_GLM54_SOURCE_DIR` during CPU replay.

On a machine with the cached GLM-5.4 image, run the [input verifier](../../models/glm54/inputs.py) from the repository root. Use a fresh output directory outside the source tree. When moving this directory to the build host, preserve relative symbolic links and executable bits. Export the path as it appears on the build host.

```bash
offline=/absolute/path/to/glm54-runtime
METAINFER_GLM54_RUNTIME_DIR= python3 -B models/glm54/inputs.py --output "$offline"
export METAINFER_GLM54_RUNTIME_DIR="$offline"
```

## Replay patches on CPU

Run `make test` or `bash tests/cpu.sh` at the repository root. Tests with missing upstream directories report skips. For `make replay`, `make release-source`, and `make release`, set all six environment variables below to absolute paths of unmodified packages. Replay applies patches in temporary directories, leaving the originals intact.

| Environment variable | Source directory |
|---|---|
| `METAINFER_DSV41_SOURCE_DIR` | `/sgl-workspace/sglang/python/sglang` from the base image. Shared profiles and Step5 also read this directory. |
| `METAINFER_FLASHINFER_SOURCE_DIR` | `/opt/sglang/lib/python3.12/site-packages/flashinfer` from the same image |
| `METAINFER_FLASH_FP8_SOURCE_DIR` and `METAINFER_FLASH_NVFP4_SOURCE_DIR` | Set both to the same `/sgl-workspace/sglang/python/sglang` from `base.lock`. |
| `METAINFER_STEP5_PREVIEW_SOURCE_DIR` | Absolute path to `python/sglang` from the verified preview archive |
| `METAINFER_GLM54_SOURCE_DIR` | `/sgl-workspace/sglang/python/sglang` from the separate `models/glm54/base.lock` image |

Use `METAINFER_STEP5_ARCHIVE` for the compressed build input and `METAINFER_STEP5_PREVIEW_SOURCE_DIR` for the extracted replay input.

Alternatively, save the following script outside the repository and run it from the repository root. It extracts sources from stopped containers, reuses `METAINFER_GLM54_RUNTIME_DIR` if set, and cleans up temporary files on exit. To prepare a release in this environment, replace the final command with `make release-source` or `make release` so replay runs before cleanup. See [release prerequisites](../developer-guide/release.md).

```bash
set -euo pipefail
work=$(mktemp -d)
base_id=
glm54_id=
cleanup() {
    if [[ -n $base_id ]]; then docker rm -v "$base_id" >/dev/null; fi
    if [[ -n $glm54_id ]]; then docker rm -v "$glm54_id" >/dev/null; fi
    rm -rf "$work"
}
trap cleanup EXIT
echo "671b0478395aa2dd81a663df398040eb44acfb341ef366cc2b8fc2ddcf6ecee0  ${METAINFER_STEP5_ARCHIVE:?}" | sha256sum -c -
tar xzf "$METAINFER_STEP5_ARCHIVE" --strip-components=1 -C "$work" \
  sglang-dfcafb2d952b6472d62626b13f94bc7c4b482841/python/sglang
base_id=$(docker create --pull never "$(cat base.lock)" /bin/true)
pkg=/sgl-workspace/sglang/python/sglang
docker cp "$base_id:$pkg" "$work/base"
docker cp "$base_id:/opt/sglang/lib/python3.12/site-packages/flashinfer" "$work/flashinfer"
export METAINFER_DSV41_SOURCE_DIR="$work/base" METAINFER_FLASHINFER_SOURCE_DIR="$work/flashinfer"
export METAINFER_FLASH_FP8_SOURCE_DIR="$work/base" METAINFER_FLASH_NVFP4_SOURCE_DIR="$work/base"
export METAINFER_STEP5_PREVIEW_SOURCE_DIR="$work/python/sglang"
if [[ -n ${METAINFER_GLM54_RUNTIME_DIR:-} ]]; then
    export METAINFER_GLM54_SOURCE_DIR="$METAINFER_GLM54_RUNTIME_DIR/sglang"
else
    glm54_id=$(docker create --pull never "$(cat models/glm54/base.lock)" /bin/true)
    docker cp "$glm54_id:$pkg" "$work/glm54"
    export METAINFER_GLM54_SOURCE_DIR="$work/glm54"
fi
bash tests/cpu.sh --full
```

Full validation fails on missing directories, skipped tests, or empty test discovery. Replay checks source reconstruction and interface contracts. Verify the built image with [tests/all.sh](../../tests/all.sh), then test actual inference.
