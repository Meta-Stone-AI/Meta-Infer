# GitHub Actions & Local Release Checks

[English](WORKFLOWS.md) · [简体中文](WORKFLOWS.zh-CN.md)

This directory provides [issue templates](ISSUE_TEMPLATE), a [pull request template](PULL_REQUEST_TEMPLATE.md), and two verification workflows. GitHub reads these templates from the default branch. Keep [workflows](workflows) aligned with [SECURITY.md](../SECURITY.md) and [release checks](../docs/developer-guide/release.md).

## Workflows

- [Verify](workflows/verify.yml) runs on pushes to any branch and when a pull request is opened, reopened or updated with new commits. The read-only CPU runner (`metainfer-cpu-py312`) needs Python 3.12 and the dependencies in `requirements-dev.txt`. It runs `make test`, `make docs-check`, `make lint`, `make docs-site` and the build context check.
- [Release](workflows/release.yml) is triggered manually (`workflow_dispatch`) on a protected release tag (`vX.Y.Z`). It verifies tag protection, repository identity, and pinned commit SHA before building and auditing a local release candidate.

## Runner Security Boundaries

- **Never attach a GPU runner to a public repository that accepts external pull requests.** Any untrusted workflow edit could target a self-hosted GPU runner.
- Keep `verify.yml` strictly CPU-only and read-only.
- Run GPU smoke tests and full release image builds on an isolated SM120 host with pre-staged offline inputs.

## Prepare Offline GPU Inputs

Install Git, Python 3.12, Bash, Make, `patch`, `tar`, `cmp`, `sha256sum`, Docker Buildx, and NVIDIA Container Toolkit on an SM120 host. Preload the base image pinned in [base.lock](../base.lock) and stage the [read-only inputs](../docs/getting-started/dependencies.md):

| Path | Input |
| --- | --- |
| `/opt/metainfer-ci/glm54` | Runtime extracted from the pinned GLM-5.4 image with `sglang/`, `site-packages/`, `bin/sgl-router` |
| `/opt/metainfer-ci/base` | Base SGLang package (`METAINFER_DSV41_SOURCE_DIR`, `METAINFER_FLASH_FP8_SOURCE_DIR`, `METAINFER_FLASH_NVFP4_SOURCE_DIR`) |
| `/opt/metainfer-ci/flashinfer` | Base FlashInfer package (`METAINFER_FLASHINFER_SOURCE_DIR`) |
| `/opt/metainfer-ci/python/sglang` | Step-5 preview source (`METAINFER_STEP5_PREVIEW_SOURCE_DIR`) |
| `/opt/metainfer-ci/preview.tar.gz` | Original Step-5 archive (`METAINFER_STEP5_ARCHIVE`) |
| `/opt/metainfer-ci/hpc.tar.gz` | Original hpc-ops archive to copy into the checkout root |

## Verify Locally

```bash
python3 -B -m unittest discover -s tests -p test_release_workflow.py
```

For full local release validation on an isolated GPU host, see the [Release Guide](../docs/developer-guide/release.md).
