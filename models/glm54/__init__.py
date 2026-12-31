"""GLM-5.4 with two prefill hosts and one decode host."""

from models import Model, Signature


def worker_plan(args, model, profile, runtime):
    from .plan import plan

    return plan(args, model, profile, runtime)


MODEL = Model(
    "glm54-nvfp4",
    None,
    "EAGLE",
    2,
    ("prefill", "decode", "router"),
    (),
    worker_plan=worker_plan,
    signature=Signature(
        ("GlmLoopForConditionalGeneration",),
        ("glm_loop",),
        78,
        6144,
        "modelopt_mixed",
    ),
)
