# Build the unified image

[English](build.md) · [简体中文](build.zh-CN.md)

[Documentation](../README.md) · [Dependencies and offline setup](dependencies.md) · [Validation](../developer-guide/validation.md) · [Release candidates](../developer-guide/release.md)

Run the commands from the repository root on Linux amd64 with Python 3.10+, Bash, Docker Buildx, tar, curl, and sha256sum. Use a Docker builder that can read local images and a Dockerfile frontend supporting `COPY --exclude`. Install Git when building from a checkout. No GPU or model weights are required.

## Choose a variant

| Command | Default local tag | Profiles in addition to native SGLang |
|---|---|---|
| `make image` or `bash tools/build_public.sh --all` | `metainfer:all` | All eight profiles |
| `bash tools/build_public.sh --base` | `metainfer:single-p1` | HY4, HY4.1 Flash, GLM-5.3, DeepSeek V4.1 Flash |
| `bash tools/build_public.sh --step5` | `metainfer:with-step5` | Base profiles and Step5 |
| `bash tools/build_public.sh --flash` | `metainfer:compat-p1` | Base profiles, GLM Flash FP8 and NVFP4, and GLM-5.4 NVFP4 |

`bash tools/build_public.sh` defaults to the full image. Specify `--base` for just the four base profiles. Set `IMAGE` to override the final tag and `SINGLE` and `WITH_STEP5` for intermediate tags. Use distinct names for each stage. The build loads images locally.

The first build fetches missing [pinned inputs](dependencies.md). Docker `RUN` steps have networking disabled. [base.lock](../../base.lock) pins the base image. The [Flash stages](../../docker/Dockerfile.full) use the same digest to build [both Flash profiles](../reference/glm53-flash.md). [Step5](../deployment/step5.md) requires the preview source archive.

For `--all` and `--flash`, the build packages a separate SGLang tree, dependencies and router from the [pinned GLM-5.4 image](../../models/glm54/base.lock) or a [local copy](dependencies.md#prepare-an-offline-build). Only `glm54-nvfp4` selects this runtime. The `--base` and `--step5` builds use only the shared base image.

## Verify source inputs and build metadata

The [context builder](../../tools/build_context.py) selects files for each stage from the [shared list](../../tools/build_context.txt) and each [model package](../../models/README.md)’s `build_inputs.txt`. In a Git checkout, paths must match the index. The builder reads actual working-tree bytes. Stage additions, deletions, and renames, then [refresh the lists](../../CONTRIBUTING.md). Content-only changes need no list update. Git-free archives use the bundled lists.

```bash
python3 -B tools/build_context.py --check
make image
docker run --rm metainfer:all --list-models
docker image inspect metainfer:all --format '{{json .Config.Labels}}'
```

The full image should report `native: true` and `packaged: true` for all eight profiles. Activation verifies digests separately.

- `org.opencontainers.image.version` comes from [VERSION](../../VERSION). `org.opencontainers.image.revision` records the Git commit with a `-dirty` suffix when tracked files have changed.
- `git archive` preserves the commit ID in `.git_archival.txt`. Git-free copies without a valid revision report `unknown`.
- The [receipt generator](../../tools/release_receipt.py) writes a temporary file that becomes `/app/receipt.json` in the image. It records the version, commit, variant, base image digests, and SHA-256 of each listed input. Build scripts separately verify the hpc-ops and Step5 archives.

## Verify the full image

```bash
make verify IMAGE=metainfer:all
make smoke IMAGE=metainfer:all
```

Keep the exact source and base images used for the build. `make verify` resolves the local tag to an image ID, checks OCI labels, build metadata, application files, patch outputs, and operator links, compares native packages, then activates all eight profiles in separate containers. Confirm the revision if sources or tags change. `make smoke` requires a GPU and checks engine imports, arguments, and routing. Test [live inference](../developer-guide/validation.md) separately.

## Check base profiles with local weights

The [four worker checks](../../tests/single.sh) invoke the base image’s interpreter directly. Provide GPUs and checkpoint directories named `Hy4-NVFP4` and `GLM-5.3-NVFP4` under `WEIGHTS_ROOT`.

```bash
IMAGE=metainfer:single-p1 bash tools/build_public.sh --base
IMAGE=metainfer:single-p1 WEIGHTS_ROOT=/data/models bash tests/single.sh
```

The script checks source paths, digests, imports, arguments, and JIT specifications. Verify full checkpoint loading and long-context generation with live services. Follow the [deployment guide](../deployment/serving.md) and run one role per container. Mount separate writable directories at `/tmp/mi-single` to preserve compilation caches. Keep the image source tree and `PYTHONPATH` intact.
