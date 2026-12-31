"""DeepSeek V4.1 Flash, standalone SM120 candidate for the unified build."""

from copy import deepcopy

from models import Model, Signature

# DSPARK's block size counts drafts; the verify window includes the anchor.
MODEL = Model(
    "dsv41-flash",
    None,
    "DSPARK",
    6,
    ("standalone",),
    (),
    signature=Signature(
        ("DeepseekV41ForCausalLM", "DeepseekV41ForConditionalGeneration", "DeepseekV4ForCausalLM"),
        ("deepseek_v41", "deepseek_v41_text"),
        40,
        None,
        "mxfp8",
    ),
)


def unified_profile(profile):
    """Translate the frozen W4 deployment without altering its legacy consumer."""
    candidate = deepcopy(profile)
    role = candidate["roles"]["standalone"]
    options, env = role["options"], role["env"]
    required = {
        "--tp-size": ["8"],
        "--pp-size": ["1"],
        "--attn-cp-size": ["8"],
        "--ep-size": ["4"],
        "--enable-prefill-cp": [],
        "--cp-strategy": ["interleave"],
        "--cuda-graph-backend-prefill": ["disabled"],
        "--speculative-algorithm": [MODEL.algorithm],
        "--speculative-dspark-block-size": ["3"],
    }
    for key, values in required.items():
        if options.get(key) != values:
            raise ValueError(f"DeepSeek standalone expects {key} {values}")
    if role["gpus"] != 8:
        raise ValueError("DeepSeek standalone expects eight GPUs")
    for key, expected in {
        "METAINFER_DSV41_ENABLE_CP_MXFP8": "1",
        "METAINFER_DSV41_ENABLE_CP_AR_QUANT": "1",
        "METAINFER_DSV41_ENABLE_CP_RS_QUANT": "1",
        "METAINFER_DSV41_ENABLE_CP_AG_QUANT": "0",
        "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "1",
    }.items():
        if env.get(key) != expected:
            raise ValueError(f"DeepSeek standalone expects {key}={expected}")
    # CP8 has a single attention DP rank. The upstream DP LM head requires >1.
    options.pop("--enable-dp-lm-head", None)
    del env["SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE"]
    options["--engram-config"] = ['{"placement":"cpu"}']
    # No matching opt-in on 168f85b3. Vision replay requires separate validation.
    env.pop("METAINFER_DSV41_ENABLE_VISION_CP_DSPARK_REPLAY", None)
    env.pop("SGLANG_CACHE_DIR", None)
    env.pop("METAINFER_DSV41_CP_MXFP8_LOG_DIR", None)  # evidence goes to the worker log
    env["FLASHINFER_AUTOTUNE_DIR"] = "/tmp/mi-single/dsv41-flash/standalone/autotune"
    env["METAINFER_DSV41_ENABLE_ADAPTIVE_PREFILL"] = "1"
    options.update(
        {
            "--speculative-dspark-block-size": [str(MODEL.window - 1)],
            # Reserve workspace for 32K CUTLASS MoE batches after decode graph capture.
            "--mem-fraction-static": ["0.70"],
            "--swa-full-tokens-ratio": [str(1 / 48)],
            "--warmups": ["single_token_health"],
            "--schedule-policy": ["lpm"],
        }
    )
    env.update(
        {
            "METAINFER_DSV41_BODY_ROWS": "576",
            "METAINFER_DSV41_BODY_SIZES": "6",
            "METAINFER_DSV41_CP_IRREGULAR": "1",
            "METAINFER_DSV41_CP_PIPELINE": "1",
            "METAINFER_DSV41_DENSE": "2",
            "METAINFER_DSV41_DENSE_TILES": "1",
            "METAINFER_DSV41_HASH_HEADS": "2",
            "METAINFER_DSV41_HCMIX": "2",
            "METAINFER_DSV41_HC_OVERLAP": "1",
            "METAINFER_DSV41_LIVE": "0",
            "METAINFER_DSV41_MARKOV": "2",
            "METAINFER_DSV41_MOEGEMM": "0",
            "METAINFER_DSV41_PACK_VERIFY": "0",
            "METAINFER_DSV41_POLICY_ACTIVE": "2",
            "METAINFER_DSV41_POLICY_BURST": "6",
            "METAINFER_DSV41_POLICY_CHUNK": "32768",
            "METAINFER_DSV41_POLICY_COALESCE": "0",
            "METAINFER_DSV41_POLICY_DELAY_MIN": "1024",
            "METAINFER_DSV41_POLICY_ENGRAM": "3",
            "METAINFER_DSV41_POLICY_HC_VERIFY": "0",
            "METAINFER_DSV41_POLICY_LATE": "2",
            "METAINFER_DSV41_POLICY_LIMIT": "8",
            "METAINFER_DSV41_POLICY_LIVE": "0",
            "METAINFER_DSV41_POLICY_MIN_STEPS": "0",
            "METAINFER_DSV41_POLICY_MTILE": "0",
            "METAINFER_DSV41_POLICY_PACKED": "1",
            "METAINFER_DSV41_POLICY_PROJECT": "1",
            "METAINFER_DSV41_POLICY_QUANTUM": "4096",
            "METAINFER_DSV41_POLICY_RADIX": "2",
            "METAINFER_DSV41_POLICY_ROWS": "1",
            "METAINFER_DSV41_POLICY_SLOPE": "0",
            "METAINFER_DSV41_POLICY_SPLIT_AFTER": "1",
            "METAINFER_DSV41_POLICY_TARGET": "1",
            "METAINFER_DSV41_POLICY_TERMINAL": "5",
            "METAINFER_DSV41_POLICY_THRESHOLD": "8192",
            "METAINFER_DSV41_POLICY_VOCAB": "1",
            "METAINFER_DSV41_POLICY_WAVES": "8",
            "METAINFER_DSV41_PREFILL_QUERY": "0",
            "METAINFER_DSV41_PREFILL_READ": "2",
            "METAINFER_DSV41_REDUCE": "2",
            "METAINFER_DSV41_ROUTES": "0",
            "METAINFER_DSV41_ROWS": "2",
            "METAINFER_DSV41_SEGMENT_MAX_BS": "12",
            "METAINFER_DSV41_TAIL_MAX_BS": "12",
            "METAINFER_DSV41_TARGET": "2",
            "METAINFER_DSV41_TOKEN_CACHE": "on",
            "METAINFER_DSV41_TRANSFER": "2",
            "METAINFER_DSV41_TRIM_PUBLICATION": "1",
            "METAINFER_DSV41_VERIFY_EARLY": "1",
            "METAINFER_DSV41_VERIFY_INDEX": "tp8-sparse-ordered",
            "METAINFER_DSV41_VOCAB": "2",
            "SGLANG_DSPARK_FUSED_ACCEPT_TAIL": "1",
            "SGLANG_FLASHINFER_MOE_FUSED_FINALIZE": "0",
        }
    )
    candidate["release"] = "dsv41-flash-168f85b3-candidate"
    return candidate
