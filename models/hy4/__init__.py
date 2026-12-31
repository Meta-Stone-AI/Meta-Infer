"""Hunyuan V4 NVFP4 execution contract."""

from models import Model, Signature

MODEL = Model(
    "hy4",
    432,
    "DFLY",
    4,
    ("prefill", "decode", "router"),
    ("attention", "kv_cache", "quantization", "speculative"),
    signature=Signature(
        ("HYV4VLForConditionalGeneration", "HYV4ForCausalLM"), ("hy_v4_vl", "hy_v4"), 78, 6144, "nvfp4"
    ),
)
