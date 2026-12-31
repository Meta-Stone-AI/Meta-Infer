# Naming conventions

[English](naming.md) · [简体中文](naming.zh-CN.md)

[Documentation](../README.md) · [Environment variables](../reference/environment-variables.md)

## Identify the interface owner

Use **Meta-Infer** for the project, `metainfer` for the Python entry point, `metainfer_kernels` for shared operators in the image, and `mi_runtime` for layout and scheduling adapters. Preserve published `--model` IDs, upstream identifiers, third-party APIs, and licenses. Check the [pinned dependencies](../getting-started/dependencies.md) before changing a patch. A prefix alone cannot establish ownership.

| Interface | Convention | Example |
|---|---|---|
| Environment variables | Project prefix and uppercase snake case. Include the model ID for model-specific features. | `METAINFER_GLM53_ENABLE_SPARSE_MLA_PREFILL` |
| CLI flags and model IDs | Lowercase with hyphens | `--model-path`, `glm53-flash-fp8` |
| Modules, functions, and scripts | Lowercase snake case. Prefix private implementations with one underscore. | `int8_all_reduce.py`, `_sparse_mla_prefill_kernel` |
| Classes and constants | PascalCase for classes, uppercase snake case for constants | `Int8AllReduce`, `ROW_BYTES` |
| Registered operators | Project namespace and operation | `metainfer::all_reduce_int8` |
| Documentation | Organize by task. Use lowercase names with hyphens. | `reference/kv-cache-layout.md` |

## Environment variables

- Follow the [vLLM namespacing convention](https://docs.vllm.ai/en/latest/configuration/env_vars/). Prefix project settings with `METAINFER_`. Keep the original NCCL, CUDA, SGLang, and FlashInfer names.
- Prefer `ENABLE_` for switches, `_MODE` or `_BACKEND` for enumerations, and `_DIR` or `_FILE` for paths. Specify units such as `_MIB`, `_MS`, or `_ROWS`. Distinguish intervals from flags and enumerated values.
- Keep values and role-specific policies in [model profiles](../../models/README.md). Update the [registry](../../metainfer/env_names.py) and [types and units](../../tools/check_naming.py) when changing keys. Check dynamically generated names, import-time reads, subprocess environments, and isolation in native mode.
- Regenerate the reference and review the diff. The generator reads repository data without exporting the host environment.

```bash
python3 -B tools/check_naming.py --write
python3 -B tools/check_naming.py
make test
```

## Operators

Follow [FlashInfer's activation API](https://docs.flashinfer.ai/api/activation.html) and name operators for the computation. For example, `silu_and_mul_quantize_fp8` returns quantized values and scales per row. Add a backend or architecture qualifier only when callers must distinguish implementations, as in `sparse_mla_prefill_sm120.py`. Use `custom` at the call site when distinguishing a local implementation from the upstream path. Document and test the conditions under which the operator returns `None`.

Use [PyTorch custom operator registration](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html) to assign each operator a unique name in the `metainfer` namespace. Give wrappers and extension modules distinct names. Share build settings between ahead-of-time and JIT compilation. After renaming a symbol, test every variant, including group sizes selected by string.

## Files and documentation

Follow [PEP 8](https://peps.python.org/pep-0008/#package-and-module-names) for Python modules. Use `check_*.py` for standalone checks and `test_*.py` for discoverable tests. Name files by purpose. Avoid author names, internal tickets, iteration numbers, and experiment labels. Update imports, patch manifests, build inputs, and tests together.

- Keep the [quickstart](../getting-started/quickstart.md) short and runnable. Document prerequisites, topology, and commands in deployment guides. Put parameter definitions in the reference and implementation details and checks in the developer guide.
- Follow the reader and contributor sections in the [vLLM documentation](https://docs.vllm.ai/en/latest/). Maintain one current page per topic and language.
- Keep English and Chinese entry points and examples in sync when changing the CLI, support matrix, or quickstart. Use the default `.md` path for English and `.zh-CN.md` for Simplified Chinese. Link each page to its translation. Maintain editable SVG and rendered PNG diagrams together. Report previews, imports, operator tests, and cluster results separately as described in [validation](validation.md).
