"""Resolve the candidate against a reviewed local checkpoint, without serving."""

import os
from pathlib import Path
import sys

from metainfer.__main__ import activate
from metainfer.plan import parser, resolve


def verify():
    args = parser().parse_args(["--model", "dsv41-flash", *sys.argv[1:]])
    if args.model != "dsv41-flash" or os.environ.get("METAINFER_USE_UNIFIED_RUNTIME") != "1":
        raise ValueError("a unified DeepSeek container is required")
    plan = resolve(args)
    if not (Path(args.model_path) / "config.json").is_file():
        raise ValueError("mount local DeepSeek weights")
    activate(args.model)
    os.environ.update(plan["env"])

    # The freshly activated files must be in place before importing the engine.
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    server = prepare_server_args(plan["argv"][4:])
    server.resolve_once()
    cfg = resolving_view(server)
    expected = dict(
        tp_size=8,
        pp_size=1,
        attn_cp_size=8,
        ep_size=4,
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=6,
        enable_prefill_cp=True,
        cp_strategy="interleave",
        moe_a2a_backend="none",
        enable_decoder_swa_bounded_replay=True,
    )
    for key, value in expected.items():
        if getattr(cfg, key) != value:
            raise RuntimeError(f"unexpected {key}={getattr(cfg, key)!r}")
    if cfg.engram_config.placement != "cpu":
        raise RuntimeError("Engram table did not resolve to CPU placement")
    from flashinfer.jit.mla import gen_sparse_mla_sm120_module
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
    from sglang.srt.layers import dsv41_cp_fp8_collectives
    from models.deepseek import cp

    spec = gen_sparse_mla_sm120_module()
    if spec.name != "sparse_mla_sm120" or "-DMI_GLM53_KV=1" in spec.extra_cuda_cflags:
        raise RuntimeError(f"unexpected FlashInfer variant {spec.name}")
    print("Resolved", DeepseekV4ForCausalLM.__name__, spec.name, expected)
    print("Imported", cp.__file__, dsv41_cp_fp8_collectives.__file__)


if __name__ == "__main__":
    verify()
