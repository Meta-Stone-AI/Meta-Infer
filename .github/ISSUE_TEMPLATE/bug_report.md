---
name: Bug report
about: Report a reproducible build, launch, correctness or performance problem
title: "[Bug] "
---

<!-- Remove tokens, hostnames, internal addresses, private model paths, prompts and generated text.
For security issues follow SECURITY.md instead of opening an issue. -->

## Expected and observed behavior

What changed? Include the last working revision if known.

## Reproduction

Give the smallest command and a sanitized error excerpt. Include relevant environment overrides,
the model profile, role, engine mode and model revision. Use placeholders for local paths.

## Environment

- Meta-Infer commit or version and image ID
- Host OS, Python and dependency versions
- For GPU issues, GPU model and count, driver, topology and parallelism

## Evidence

List checks already run and any skipped cases. For performance regressions include the baseline,
input and output lengths, concurrency, warmup, cache state and repeated measurements.
