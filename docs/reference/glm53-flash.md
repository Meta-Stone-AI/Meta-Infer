# GLM-5.3 Flash runtime compatibility

[English](glm53-flash.md) · [简体中文](glm53-flash.zh-CN.md)

[Documentation](../README.md)

Both single-node profiles use EAGLE with four verification positions. Run `bash tools/build_public.sh --all` to include all profiles or use `--flash` to omit Step5.

The [build](../../docker/Dockerfile.full) prepares three temporary environments from the same [SGLang v1.0.0 image digest](../../base.lock). The shared base retains the upstream files. The [FP8 stage](../../models/glm53_flash/fp8/README.md) applies the TP8 patches. The [NVFP4 stage](../../models/glm53_flash/nvfp4/README.md) builds on FP8, applies the TP4 patches, and compiles three CUDA libraries.

The [packager](../../tools/bundle_flash.py) compares each variant against the pristine base. The serving image keeps one engine under `/runtimes/shared`, plus the changed files and `/runtimes/<profile>/files.json` for each profile. At startup, [activation](../../metainfer/overlay.py) checks file hashes and applies the selected changes in the container's writable layer. The NVFP4 manifest includes inherited FP8 changes, so you can activate NVFP4 directly. Use a fresh container for each profile.

| Profile | Required features | Files to verify |
| --- | --- | --- |
| [FP8](../../models/glm53_flash/profiles/glm53-flash-fp8.json) | TP8, CP8, KDA owner projection, FP8 AllGather and ReduceScatter, SM12x MoE | [12 targets](../../models/glm53_flash/optimizations/glm53-flash-fp8.json), including Python startup hooks and expert kernels |
| [NVFP4](../../models/glm53_flash/profiles/glm53-flash-nvfp4.json) | TP4 and CP4 per replica, linear replay, FP4 KV reads and writes, NVFP4 draft expert cache | [31 targets](../../models/glm53_flash/optimizations/glm53-flash-nvfp4.json), including a two-step patch chain and the custom reduced head |

## Release baselines

| Profile | Release ID in the profile | Baseline date |
| --- | --- | --- |
| FP8, TP8 | `glm53-flash-optimized-r1` | 2026-11-08 |
| NVFP4, two TP4 replicas | `glm53-flash-tp4-nvfp4-comm-fp8-r1` | 2026-12-21 |

The dates identify the original deployment recipes. Both profiles use SGLang v1.0.0. The NVFP4 profile uses a per-request KDA replay ring and four-GPU NVFP4 collectives with FP8 return for eligible reductions. Each replica admits up to 48 active requests. Compare performance only with measurements that use the same replica layout, cache policy, and communication path.

## Check a source tree

Run these commands from the repository root. Point `--source` at the SGLang Python package.

```bash
python3 tools/glmflash_check.py --model glm53-flash-fp8 --source /checkout/python/sglang
python3 tools/glmflash_check.py --model glm53-flash-nvfp4 --source /checkout/python/sglang
```

This check determines whether the release patches apply directly. A clean upstream checkout lacks the prerequisite patches. A Python package alone also excludes the FP8 `.pth` hooks and the NVFP4 reduced head. The checker marks targets outside the package as `external` and exits with status 1.

## Verify the build outputs

Set `INPUT_ROOT` and `OUTPUT_ROOT` to unpacked filesystem roots before and after the release patches. Use complete trees for this check. Each profile directory in the serving image contains only a subset of the files.

```bash
model=glm53-flash-nvfp4
python3 tools/glmflash_check.py --model "$model" --root "${INPUT_ROOT:?}"
python3 tools/glmflash_check.py --model "$model" --root "${OUTPUT_ROOT:?}" --verify
```

The first command checks whether the runtime can accept the patches. The second verifies the final file hashes and checks where the implementation reads critical settings. Both commands are read-only. Use `--optimizations` to select a different manifest directory. Resolve any mismatch by checking the base image or porting the patch before rebuilding.

Run `IMAGE=metainfer:all bash tests/all.sh` to check activation for each profile in a fresh container. Then run the [container and GPU checks](../developer-guide/validation.md) with real checkpoints. Verify NUMA placement, graph replay, short requests, long-context retrieval and prefix reuse. Test each NVFP4 replica separately. File hashes alone cannot establish which kernels ran on the GPU.
