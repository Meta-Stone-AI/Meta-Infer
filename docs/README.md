# Meta-Infer documentation

[English](README.md) · [简体中文](README.zh-CN.md)

[Project overview](../README.md) · [Quickstart](getting-started/quickstart.md)

Start with the [CPU-only preview](getting-started/quickstart.md) to inspect an optimized launch plan. For a running service, choose a profile and topology from the [model table](../README.md) before building the image.

| Task | Guide |
|---|---|
| Build an image | [Build variants](getting-started/build.md) · [Pinned inputs and offline replay](getting-started/dependencies.md) · [Troubleshooting](getting-started/troubleshooting.md) |
| Deploy | [Native and optimized routing](deployment/routing.md) · [Single-host and three-host services](deployment/serving.md) · [GLM-5.4 on three hosts](deployment/serving.md#glm54) · [HY4.1 Flash on one host](deployment/serving.md#hy41-flash) · [Step5 on two hosts](deployment/step5.md) |
| Configure | [Environment variables](reference/environment-variables.md) |
| Trace an optimization | [Profiles and operators](reference/optimizations.md) · [KV layout](reference/kv-cache-layout.md) · [DeepSeek](reference/deepseek-v41-flash.md) · [GLM Flash](reference/glm53-flash.md) |
| Contribute | [Contributor guide](../CONTRIBUTING.md) · [Naming conventions](developer-guide/naming.md) · [Extending the engine](developer-guide/extensions.md) |
| Measure performance | [Run a diagnostic comparison](../benchmarks/README.md) |
| Verify a change | [Test coverage](developer-guide/validation.md) · [Local release checks and rollback](developer-guide/release.md) |

See the [serving stack](assets/serving-stack-en.svg) for the request path and the [deployment diagram](assets/deployment-en.svg) for replica and worker placement.

## Follow a request through the source

The [launcher](../metainfer/plan.py) reads [checkpoint metadata](../models/detection.py) or accepts an explicit profile. The [SGLang adapter](../engine/sglang) turns [role settings](../models/README.md) into a command. The [activation code](../metainfer/overlay.py) verifies the selected files and applies the profile’s changes to the writable layer of a fresh container. Native mode only verifies the upstream installation. The [operator map](../patches/operators.json) connects SGLang import paths to the shared [kernel sources](../kernels).

## Add a model

Follow the [model package guide](../models/README.md) to register a deployment profile, build a private patch set, and check the generated command. The [Flash runtime guide](reference/glm53-flash.md) explains how the two quantization variants share a pinned engine.
