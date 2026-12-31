# Model packages

[English](README.md) · [简体中文](README.zh-CN.md)

Each package declares a single `MODEL` or a sequence of `MODELS` in `__init__.py`. The launcher looks up each deployment ID in the package's `profiles/<id>.json`. The build copies the profiles available in the selected image to `/app/profiles/`.

| Model | Package entry points |
| --- | --- |
| HY4 | [Role settings](hy4/profiles/hy4.json) · [Patches](hy4/patches/manifest.json) |
| HY4.1 Flash NVFP4 | [Role settings](hy41_flash/profiles/hy41-flash.json) · [Patches](hy41_flash/patches/manifest.json) |
| GLM-5.3 | [Role settings](glm53/profiles/glm53.json) · [Patches](glm53/patches/manifest.json) |
| GLM-5.4 NVFP4 | [Role settings](glm54/profiles/glm54-nvfp4.json) · [Runtime source](glm54/base.lock) · [First and last stages](glm54/patches/boundary.json) · [Loop stage](glm54/patches/loop.json) · [Decode](glm54/patches/decode.json) · [Three-host example](../examples/glm54.sh) |
| DeepSeek V4.1 Flash | [Profile](deepseek/profiles/dsv41-flash.json) · [Patches](deepseek/patches/manifest.json) |
| GLM-5.3 Flash | [FP8](glm53_flash/fp8/README.md) · [NVFP4](glm53_flash/nvfp4/README.md) |
| Step5 | [Launch plan](step5/plan.py) · [Precompilation](step5/precompile.py) · [Build](step5/build.py) · [Warmup](step5/warmup.py) |

The `hy41-flash` profile uses the original `RadixArk/Hy4.1-flash-NVFP4` checkpoint. The earlier HY4 Flash model shares the `HYV4FlashForConditionalGeneration` architecture. To distinguish the two, the [matching rules](hy41_flash/__init__.py) also require `dfly_mtp_fusion=fuse012`, `dfly_enable_logit_correction=true` and `dfly_block_size=8`. Anchor sampling must be enabled, hidden correction disabled and the logit correction slot count set to seven. Keep the checkpoint metadata intact. The [deployment profile](hy41_flash/profiles/hy41-flash.json) sets the five-position verification window.

The [GLM-5.4 signature](glm54/__init__.py) requires `GlmLoopForConditionalGeneration` and `model_type=glm_loop`. The [matching rules](detection.py) check `quant_method=modelopt_mixed` and `quant_algo=MIXED_PRECISION` in `quantization_config`. Preserve `num_hidden_layers=78` and `hidden_size=6144` in `text_config`. The 26 initial layers, 28 loop layers and 24 final layers count once in the checkpoint. Running the loop twice gives 106 layer executions per forward pass. See the [stage assignments](../docs/deployment/serving.md#glm54).

## Add a standalone model to the base SGLang image

Declare the deployment ID, roles and operator dependencies in `models/demo/__init__.py`. Keep imports lightweight so listing models does not load GPU libraries.

```python
from models import Model

MODEL = Model("demo", None, None, None, ("standalone",), ())
```

Define the profile in `models/demo/profiles/demo.json`.

```json
{
  "release": "demo",
  "roles": {
    "standalone": {
      "port": 30000,
      "gpus": 1,
      "options": {"--tp-size": ["1"]},
      "env": {}
    }
  }
}
```

From the repository root, stage the package and generate its build input list. The build accepts only tracked files. Run `make docs-update` before committing to regenerate the environment variable reference.

```bash
git add models/demo
python3 tools/build_context.py --write
git add models/demo/build_inputs.txt
python3 -m metainfer --model demo --dry-run
bash tools/build_public.sh --base
```

## Customize a model

If prefill and decode need different implementations, declare `role_overlays=("prefill", "decode")` in the model contract and provide `patches/<role>/manifest.json` for each role. Keep role targets separate from common targets. Run each role in a fresh container so its patches apply to the expected base files. See [HY4.1 Flash](hy41_flash/__init__.py).

For engine changes, add `patches/manifest.json` to the package. See the [DeepSeek manifest](deepseek/patches/manifest.json) for the schema. Base variants in the same package share a patch set. The build checks input, patch and output hashes in a temporary directory. Each serving container activates the changes for its selected model. Keep checkpoints, private keys and local caches out of the package.

Use `signature` for checkpoint detection, `worker_plan` for custom launch arguments and `before_worker` for initialization. New CUDA toolchains, upstream engines or distributed topologies may require additional build stages and validation.

HY4 and GLM-5.3 share the prefill and decode runtime. Step5 layers a pinned preview tree on top of it. The Flash build derives NVFP4 from FP8 and packages each profile’s changes relative to the shared base. Package-local `optimizations/` directories contain inputs for model-specific patches and legacy image builds. A `shared:` prefix resolves to the [common optimization files](../patches/common/optimizations).
