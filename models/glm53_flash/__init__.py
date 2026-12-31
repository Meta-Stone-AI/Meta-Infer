"""Standalone GLM Flash profiles on the shared SGLang runtime."""

from models import Model, Signature

# Neither release uses the disaggregated GLM 5.3 cache transfer contract.
MODELS = (
    Model(
        "glm53-flash-fp8",
        None,
        "EAGLE",
        4,
        ("standalone",),
        ("attention", "communication", "moe"),
        signature=Signature(
            ("Glm5NextForConditionalGeneration",), ("glm5_next", "glm5_next_text"), 45, 4096, "fp8"
        ),
    ),
    Model(
        "glm53-flash-nvfp4",
        None,
        "EAGLE",
        4,
        ("standalone",),
        ("attention", "communication", "kv_cache", "moe"),
        signature=Signature(
            ("Glm5NextForConditionalGeneration",), ("glm5_next", "glm5_next_text"), 45, 4096, "nvfp4"
        ),
    ),
)
