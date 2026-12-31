"""GLM-5.3 NVFP4 execution contract."""

from models import Model, Signature

MODEL = Model(
    "glm53",
    464,
    "EAGLE",
    4,
    ("prefill", "decode", "router"),
    ("attention", "kv_cache", "communication", "moe"),
    signature=Signature(("GlmMoeDsaForCausalLM",), ("glm_moe_dsa",), 78, 6144, "nvfp4"),
)
