# Contributing to Meta-Infer

[English](CONTRIBUTING.md) · [简体中文](CONTRIBUTING.zh-CN.md)

Start with the [quickstart](docs/getting-started/quickstart.md). Keep each change focused on one model, shared optimization or deployment issue. For a suspected vulnerability, follow the [private reporting guide](SECURITY.md).

## Set up a checkout

Run commands from the repository root. Use Python 3.10 or later, Bash, Make and `patch`. Python 3.12 matches the serving image. The CPU tests and launch previews use the Python standard library.

```bash
make test
make docs-check
```

For linting, formatting and a local documentation build, install the development dependencies in a virtual environment.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
make lint
make docs-site
```

Serve the local site with `python3 -m http.server 8000 --bind 127.0.0.1 --directory site` and open [localhost](http://127.0.0.1:8000/). Search and version selection work without a CDN. Use a Git checkout and stage new pages and linked files first. The builder reads tracked paths from the index and their content from the working tree.

Each build refreshes the directory named by [VERSION](VERSION). To assemble documentation from multiple reviewed checkouts, run `python3 tools/build_docs.py --output-dir /absolute/path/to/site` in each checkout with the same initially empty output directory. Build the desired landing version last. Review linked source text and directory listings before sharing a site.

Optionally run `pre-commit install` to enable the [local hooks](.pre-commit-config.yaml) in your checkout. Use `make format` to apply formatting and inspect the diff. Preserve byte-for-byte copies of frozen sources, patch context, licenses and recorded inputs. Changes to these files can invalidate the patch chain.

## Choose the right layer

- Define a checkpoint signature in the [model package](models/README.md) if its metadata allows reliable [automatic detection](models/detection.py). Test a supported checkpoint, an unsupported variant and conflicting metadata. Leave unrelated models on the native path.
- Put role-specific options and environment variables in [model profiles](models/README.md). Keep machine addresses, credentials, model files and local paths out of the repository. Use documentation addresses in examples.
- Keep upstream changes in the relevant patch manifest. Record the upstream revision, input and output hashes, license and applicable notices. Check that each patch applies to a clean upstream tree and fails on incompatible inputs.
- Keep model-specific dependencies isolated. Native activation must preserve upstream SGLang and FlashInfer files. A missing component for a matched optimized profile should produce an actionable error.

## Update interfaces and build inputs

Follow the [naming guide](docs/developer-guide/naming.md). Run `make docs-update` after editing profile settings or the variable registry. Review the generated [environment reference](docs/reference/environment-variables.md), then run `make docs-check`. Record public interface changes in the [changelog](CHANGELOG.md). Update the upgrade checks when deployment templates or mounts change.

When a command changes, update both READMEs, both quickstarts and the relevant [deployment guide](docs/deployment/serving.md). Keep links working when moving a page.

The [build context tool](tools/build_context.py) selects paths from the Git index and reads their working-tree contents. When adding, deleting or renaming a build input, stage the intended paths first. Then refresh and review the file list.

```bash
python3 -B tools/build_context.py --write
git diff -- tools/build_context.txt models/
git status --short
# Review generated lists, including any new files, before staging them.
git add -- tools/build_context.txt models/*/build_inputs.txt
python3 -B tools/build_context.py --check
```

Review new lists in `models/<package>/build_inputs.txt` before staging them. Include the [shared list](tools/build_context.txt) and affected package lists in the same change. An exported source archive uses these lists without Git. Keep weights, secrets and build caches outside the listed inputs.

## Verify the change

Check the skipped tests in the CPU output. For full source replay, prepare the [six source directories](docs/getting-started/dependencies.md) and run `make replay`. Any skipped test fails this check.

After changing image assembly or runtime activation, build the affected variant. The following commands check the complete image on a trusted build host.

```bash
make image
make verify
make smoke
```

The verification step compares the image with the checkout and checks native isolation and all eight profiles. Smoke checks need a GPU and exercise worker and router argument parsing. Verify real generation separately before drawing conclusions about output quality or throughput. Run trusted image jobs on separate infrastructure from unreviewed submissions.

## Describe the evidence

Include the affected profiles, reproduction commands, checks actually run and any skipped hardware cases. For performance claims, report hardware, topology, model revision, context lengths, concurrency, cache state, warmup and the comparison baseline. Distinguish measured results from expected effects and remove credentials and private deployment data from submitted logs.

With the replay inputs available, maintainers can prepare a local source package with `make release-source` or run the complete [candidate workflow](docs/developer-guide/release.md) with `make release`. Publication is a separate decision.
