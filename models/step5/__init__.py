from models import Model, Signature


def worker_plan(args, model, profile, runtime):
    from .plan import plan

    return plan(args, model, profile, runtime)


def before_worker(plan, env):
    from .precompile import precompile

    precompile(plan, env)


MODEL = Model(
    "step5",
    None,
    "EAGLE",
    4,
    ("prefill", "decode", "router"),
    (),
    worker_plan=worker_plan,
    before_worker=before_worker,
    signature=Signature(
        ("Step5ForConditionalGeneration", "Step5ForCausalLM"), ("step5_vl", "step5"), 92, None, "nvfp4"
    ),
)
