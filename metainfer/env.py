"""Keep project settings separate from framework and system variables."""

import os

from .env_names import PROJECT_KEYS

# Only strip reserved project prefixes and exact retired keys. Framework settings
# such as SGLANG_STEP5_QUANTIZE_BF16_MOE must still reach the engine.
_PRIVATE_PREFIXES = (
    "HY4_",
    "MI_",
    "SGLANG_DSV41_CP_",
    "SGLANG_GLM53_",
    "SGLANG_HY4_",
    "STEP5_",
)
_RETIRED_KEYS = frozenset(
    (
        "CP_MOVE_RECEIPTS",
        "FLASHINFER_B12X_NVFP4_MICRO_KERNELS",
        "QCOMM",
        "SGLANG_AG_FP8",
        "SGLANG_CP_AG_FP4",
        "SGLANG_CP_AG_FP8",
        "SGLANG_CP_AG_FP8_MIN_ROWS",
        "SGLANG_CP_MOVE",
        "SGLANG_CP_MOVE_CHECK",
        "SGLANG_CP_NOOP_CAT",
        "SGLANG_CP_PERM",
        "SGLANG_CP_RS_FP8",
        "SGLANG_CP_RS_FP8_BLOCK",
        "SGLANG_CP_RS_FP8_MIN_ROWS",
        "SGLANG_DCP_HANDOFF_DIR",
        "SGLANG_DCP_PACK_PINNED_METADATA",
        "SGLANG_DCP_PACK_TRANSFER_STREAM",
        "SGLANG_DSV41_SHARED_OVERLAP",
        "SGLANG_EXPERIMENTAL_VISION_CP_DSPARK_REPLAY",
        "SGLANG_EXPERIMENT_DCP_HANDOFF_OBSERVER",
        "SGLANG_EXPERIMENT_DCP_HANDOFF_SHARDS",
        "SGLANG_FUSION_PP_CHECKSUM_V2",
        "SGLANG_FUSION_QAR_MAX_TOKENS",
        "SGLANG_HY4F_DUMP_DIR",
        "SGLANG_KDA_FP8",
        "SGLANG_KDA_FP8_MIN_TOKENS",
        "SGLANG_MOE_FP8_PARTIALS",
        "SGLANG_MOE_FP8_PARTIALS_MIN_TOKENS",
        "SGLANG_PARALLEL_PROMPT_ENCODE_IDS_ONLY",
        "SGLANG_PARALLEL_PROMPT_ENCODE_MAX_CHUNKS",
        "SGLANG_PD_D_HIERARCHY_MAX_ROWS",
        "SGLANG_PD_HISPARSE_COMPACT_INDEX_K",
        "SGLANG_REQUEST_LIFECYCLE_LOG",
        "SGLANG_STEP5_HETERO_PD",
        "SGLANG_STEP5_NVFP4_DECODE_SPLIT_KV",
        "SGLANG_STEP5_NVFP4_PREFILL_FP8",
        "SGLANG_STEP5_PREFILL_SWA_BRANCH_RETENTION",
        "SGLANG_STEP5_SM120_PREFILL_FP4_LONG_QK",
        "SGLANG_STEP5_SM120_PREFILL_FP4_QK",
        "SGLANG_STEP5_SM120_PREFILL_VALUE_UNPACK",
        "SGLANG_STEP5_SWA_FP8_DIRECT",
        "SGLANG_STEP5_SWA_KV_FP8",
        "SGLANG_UNIBOOST_ALPHA_US_PER_TOKEN",
    )
)


def is_retired(key):
    return key.startswith(_PRIVATE_PREFIXES) or key in _RETIRED_KEYS


def getenv(name, default=None, *, source=None):
    """Read a project setting before a worker environment is available."""
    return (os.environ if source is None else source).get(name, default)


def validate_profile(settings):
    for name in settings:
        if is_retired(name) or (name.startswith("METAINFER_") and name not in PROJECT_KEYS):
            raise ValueError(f"Unknown project setting {name}")


def worker_environment(inherited, overrides):
    """Plan values, including empty strings, override inherited settings."""
    validate_profile(overrides)
    return {**{k: v for k, v in inherited.items() if not is_retired(k)}, **overrides}
