"""Hunyuan 4.1 Flash NVFP4 deployment contract."""

from models import Model, Signature


def worker_plan(args, model, profile, runtime):
    from .plan import plan

    return plan(args, model, profile, runtime)


MODEL = Model(
    "hy41-flash",
    None,
    "DFLY",
    5,
    ("prefill", "decode", "router"),
    (),
    worker_plan=worker_plan,
    role_overlays=("prefill", "decode"),
    signature=Signature(
        ("HYV4FlashForConditionalGeneration", "HYV4FlashForCausalLM"),
        ("hy_v4_flash",),
        42,
        3072,
        "nvfp4",
        # Earlier HY4 Flash checkpoints share the architecture but use slot0.
        required_metadata=(
            ("dfly_mtp_fusion", "fuse012"),
            ("dfly_enable_logit_correction", True),
            ("dfly_sample_from_anchor", True),
            ("dfly_enable_hidden_correction", False),
            ("dfly_block_size", 8),
            ("dfly_logit_correction_num_slots", 7),
        ),
    ),
)
