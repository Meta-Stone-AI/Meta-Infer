# Prepare a release candidate

[English](release.md) · [简体中文](release.zh-CN.md)

[Documentation](../README.md) · [Changelog](../../CHANGELOG.md) · [Dependencies and offline replay](../getting-started/dependencies.md) · [Validation](validation.md)

[VERSION](../../VERSION) defines the release version. The commands below create and verify local artifacts. They do not publish a release or push an image to a registry.

The full build uses `metainfer:all` locally. For distribution, record the image tag, image ID and full commit ID. Use a distinct tag such as `metainfer:1.0.0-oss-<sha12>` for a rebuild of the same version and keep the previous image available for rollback.

## 1. Pin the source

Use a clean checkout with all intended changes committed. Check the revision, version, [shared build inputs](../../tools/build_context.txt), and each model's `build_inputs.txt`. When adding or removing files, stage the paths and follow the [model package guide](../../models/README.md) to refresh and stage the lists. Keep temporary files and weights outside build inputs. Install Python 3.10 or later, Bash, Make, and `patch`. Set the [six replay variables](../getting-started/dependencies.md).

```bash
git status --short
git rev-parse HEAD
cat VERSION
python3 -B tools/build_context.py --check
```

For a source-only candidate, run `make release-source`. It exports the commit with `git archive`, compares build input hashes, and runs `make replay` and `make docs-check` in the extracted tree. A skipped test fails replay. The archive stores the full commit ID in `.git_archival.txt` and works without `.git`. The output path includes the version and the first 12 characters of the commit ID.

```bash
make release-source
revision=$(git rev-parse HEAD)
version=$(cat VERSION)
out="dist/${version}-${revision:0:12}"
(cd "$out" && sha256sum -c SHA256SUMS)
tar -tzf "$out/Meta-Infer-$version.tar.gz" | sed -n '1,10p'
```

Retain `Meta-Infer-<version>.tar.gz`, `receipt.json`, and `SHA256SUMS`. The receipt includes the version, commit, variant, pinned images, and input hashes. Verify the source of the checksums through a trusted channel. Git and gzip versions can affect archive bytes. For cross-platform comparisons, verify each archive with its own checksums, then compare `gzip -dc "$out/Meta-Infer-$version.tar.gz" | sha256sum` and the receipts.

## 2. Build and verify the full image

Use a trusted Linux amd64 host with Docker Buildx supporting OCI attestations, the containerd image store, Dockerfile frontend 1.19 or later for `COPY --exclude`, tar, curl, sha256sum, and one SM120 GPU. Prepare the [base images and archives](../getting-started/dependencies.md). For offline builds, place `hpc.tar.gz` in the repository root and set `METAINFER_STEP5_ARCHIVE` to the absolute path of the Step5 archive. Both archives must pass digest checks. For GLM-5.4, keep the pinned image available locally or point `METAINFER_GLM54_RUNTIME_DIR` at the verified runtime directory. Set `METAINFER_GLM54_SOURCE_DIR` to its `sglang/` subdirectory for replay.

Run `make release` directly or after building a source-only candidate at the same commit. The default image tag is `metainfer:rc-<sha12>`. The example sets it explicitly. Use a distinct tag for each candidate.

```bash
revision=$(git rev-parse HEAD)
export IMAGE="metainfer:rc-${revision:0:12}"
make release
docker run --rm --pull=never "$IMAGE" --list-models
docker image inspect "$IMAGE" --format '{{.Id}} {{json .RootFS.Layers}} {{json .Config.Labels}}'
```

The workflow requires replay with zero skips and passing documentation checks. It builds from the exported commit and runs image and GPU tests. On failure, preserve the logs and revision before rebuilding. BuildKit attaches minimal provenance to the full image's OCI index. The workflow records all three stage digests and Buildx metadata in `build-records.json`. The local image ID must match the build digest. Successful runs add `image.json` with the image ID, tag, platform, layers, and passed checks, and refresh `SHA256SUMS`. Docker retains the image locally. Reserve the output directory for this commit.

- `make verify` resolves the local image ID and checks the OCI labels `org.opencontainers.image.version` and `org.opencontainers.image.revision`, the image's `/app/receipt.json`, application files, patch outputs, and operator links against the source. It compares native SGLang and FlashInfer files and activates each of the eight profiles in a fresh container.
- `make smoke` imports worker and router modules and checks argument parsing without loading weights or running inference.
- `make dsv41-scales` uses synthetic inputs on the same image ID to check DeepSeek decode shards, MXFP8 scales, matrix multiplication, and CUDA Graph replay. Select one SM120 GPU as described in [GPU validation](validation.md).

## 3. Verify and distribute the image

Tags are mutable. Match the local image ID to the candidate records and review the dependencies, licenses, and software inventory. Check the source package and bundled dependencies separately. See [NOTICE](../../NOTICE). Exclude weights, user input, host details, and credentials from release artifacts.

For offline delivery, export the verified image to a separate directory outside the checkout. Use the same `IMAGE` as above. For a new build of the same version, set `RELEASE_TAG="metainfer:1.0.0-oss-${revision:0:12}"` to preserve the earlier `metainfer:1.0.0` tag.

```bash
RELEASE_TAG=${RELEASE_TAG:-metainfer:$(cat VERSION)}
docker tag "${IMAGE:?}" "$RELEASE_TAG"
export IMAGE="$RELEASE_TAG"
transfer=$(mktemp -d)
docker save "${IMAGE:?}" -o "$transfer/metainfer.tar"
(cd "$transfer" && sha256sum metainfer.tar > SHA256SUMS)
printf '%s\n' "$transfer"
```

### Audit the archive offline

Keep a trusted copy of the full release directory and its checksums. Install [Syft](https://github.com/anchore/syft/releases) in an isolated environment and verify the version and download digest. This example uses 1.58.0. The script stages a verified OCI layout so Syft can read large layers directly. Point `TMPDIR` to local storage with room for at least one archive plus Syft's temporary files. Set `SYFT` to the executable's absolute path if needed.

```bash
revision=$(git rev-parse HEAD)
out="dist/$(cat VERSION)-${revision:0:12}"
bash tools/audit_distribution.sh "$out" "$transfer/metainfer.tar" "$transfer/review"
(cd "$transfer/review" && sha256sum -c SHA256SUMS)
```

The [audit script](../../tools/audit_distribution.sh) checks the release files, layer digests, and the link between the BuildKit attestation and the runnable manifest. It generates SPDX JSON and a Syft inventory offline and cross-checks the configuration and runnable manifest digests. Git history, environment files, and unsafe paths in any layer fail the audit. The script keeps partial results in a new directory on failure. Review [third-party notices](../../THIRD_PARTY_NOTICES.md), actual packages, and license files. Investigate missing entries, unknown licenses, host-specific paths, and vendored code. Unsigned provenance cannot establish builder identity. Only an authorized publisher may sign a release.

#### Inspect individual layers

On a trusted machine with Python 3.10 or later, use a single-image OCI tar and an independently retained release record. Leave the outer tar uncompressed for random access. This example applies to the final `FROM scratch` stage of `docker/Dockerfile.full`.

```bash
python3 -B tools/audit_layers.py image.tar --image-json image.json --scratch --require-provenance > layers.json
```

- `--image-json` checks `image_id` and ordered `layers`. If you have only a complete SHA-256 ID, use `--image-id` with a manifest digest, single-platform index digest, or configuration digest.
- Keep `--require-provenance` for this workflow. Use a trusted index digest to bind the archive to BuildKit SLSA v1 provenance. The script checks the sizes and digests of the attestation manifest, empty configuration, and in-toto statement. Index references and both subjects must identify the same runnable manifest. Missing provenance yields `provenance: null` by default and fails strict mode. Both modes reject malformed attestations and unexpected attachments. Verify builder identity separately.
- For direct inheritance, pass `--base-layers base.json` with the trusted base's `RootFS.Layers` JSON array. Only an exact prefix counts as inherited. Unspecified origins appear as `unknown`. Files copied from other stages count as new layers. Their original source cannot be inferred from the layer digest.
- Exit code 0 means the manifest, configuration, stored layer digests, and uncompressed `diff_id` values passed verification. The report counts path categories across layers, including overwritten and deleted entries, and lists whiteouts separately. It includes up to five example paths per category and origin. Layer numbers start at zero. Redact sensitive paths before sharing the report.
- Filename matching can miss sensitive data or flag benign files. The script does not inspect contents for secrets, reconstruct the final filesystem, or verify signatures. It accepts raw tar and gzip layers. Multiple images, unreferenced payloads, mismatched digests, or unsupported formats cause a nonzero exit.

### Verify on each target node

Transfer the image and checksum records through a trusted channel. Run these commands in the transfer directory using the original `IMAGE` value.

```bash
sha256sum -c SHA256SUMS
docker load -i metainfer.tar
docker run --rm --pull=never "${IMAGE:?}" --list-models
docker image inspect "$IMAGE" --format '{{.Id}} {{json .RootFS.Layers}} {{json .Config.Labels}}'
```

Confirm that every node lists eight profiles and the native runtime. Storage backends may show either the manifest or configuration digest as the image ID. Compare the archive digest, the configuration digest referenced by the manifest, and the ordered layers. Reserve base images and intermediate tags for builds and comparisons.

## 4. Test serving and prepare rollback

Follow the [serving guide](../deployment/serving.md) and [two-node Step5 guide](../deployment/step5.md).

| Deployment | Minimum checks |
|---|---|
| Native | Verify automatic routing, regular responses, and stream termination on the same unsupported checkpoint. |
| HY4 and GLM-5.3 | Run two prefill nodes and one decode node. Use a router from the same image for short requests and long-context passkey retrieval. |
| [GLM-5.4 NVFP4](../deployment/serving.md#glm54) | Check all three prefill stages and the KV handoff to decode. Test a short request, long-context retrieval and a repeated prefix through the router. Verify native and other profiles in fresh containers. |
| [HY4.1 Flash](../deployment/serving.md#hy41-flash) | Assign four GPUs per worker on one node. Check FP8 KV transfer and send short and streaming requests through the router. |
| Step5 | Use one prefill node and one decode node. Verify precompilation, heterogeneous KV transfer, and router responses. |
| GLM Flash FP8 and NVFP4 | Check NUMA placement, visible GPUs, checkpoint loading, and generation for each replica. |
| DeepSeek | Verify checkpoint code provenance, model detection, parallel topology, and actual responses. |

Record the revision, image, model version, hardware, topology, commands, and level of validation for each result. List missing checkpoints or hardware as gaps.

Retain the previous image ID, arguments, and mounts. Switch traffic only after all new roles are ready. Keep prefill and decode KV layouts on the same version. Follow the [shutdown procedure](../deployment/serving.md#pd-shutdown) to verify clean exits and GPU memory release. Restore the entire previous topology on rollback and recheck each role and the gateway.

### Verify the rollback image and process state

Start the retained image in advance with real weights and the same topology. Compare stream termination, long-context retrieval, and multi-turn outputs. For DeepSeek V4.1 Flash, check FlashInfer autotuning and graph capture after weight loading. Reject any rollback image with a `b_descale` shape error. Treat a backport as a new image. Record the baseline, full patch digest, build ID, and image ID. Changes shared across versions can fail in both.

Save complete logs and container state in a separate directory per worker. Omit `--rm` for workers under review. After stopping the worker and confirming exit, run these commands from the repository root with `container` set to its name or ID.

```bash
docker logs "$container" >worker.log 2>&1
docker inspect --format '{{json .State}}' "$container" >worker-state.json
python3 -B release/check_shutdown.py worker-state.json worker.log
```

Exit code 1 indicates a process fault, forced cleanup, or nonzero exit. Code 2 indicates invalid input. Code 3 means missing shutdown signals or warnings require review. Code 0 means no known fault matched the supplied evidence. Check log completeness, container identity, router state, in-flight requests, and GPU resources separately. Count warning lines before and after the first SIGTERM. TCPStore disconnects and nanobind cleanup messages can repeat for one incident. Keep raw output and review warning timing and resource changes across restarts.

### Generate a review summary

Set `review` to the completed audit directory and `out` to the matching release directory. The summary includes image identity, archive digests, and record counts. Inconsistencies fail the command. Use trusted final inputs and checksums.

```bash
python3 -B release/summary.py "$out/image.json" "$review" > release-summary.json
```

The summary omits local filenames, package lists, and build sessions. Retain the full SBOM and complete signature, archive, and redistribution checks separately. Images assembled from scratch may lack package databases. Extract package names, versions, and file lists from the relevant build stages, verify final file digests or symlink targets, and flag unmatched entries. Deduplicate records across formats and sources.
