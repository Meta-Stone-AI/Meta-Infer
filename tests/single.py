"""Verify both roles in independent worker processes with real checkpoint configs."""

import hashlib
import json
import os
from pathlib import Path
import sys

from metainfer.plan import parser, resolve

model, role = sys.argv[1:]
args = ["--model", model, "--role", role, "--interface", "eth0", "--ib", "mlx5_0"]
if role == "prefill":
    args += ["--host", "192.0.2.10", "--prefill-host", "192.0.2.10", "--rank", "0"]
else:
    args += ["--host", "192.0.2.12"]
plan = resolve(parser().parse_args(args))
from metainfer.__main__ import activate

activate(model)
os.environ.update(plan["env"])
for path, expected in json.loads(Path("/app/single-receipts.json").read_text()).items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
import sglang
import flashinfer
import torch
from sglang.srt.plugins import load_plugins
from sglang.srt.server_args import prepare_server_args
from sglang.srt.arg_groups.model_override_base import resolving_view
from flashinfer.jit.mla import gen_sparse_mla_sm120_module
from sglang.srt.layers.attention import dsa_backend  # noqa: F401 - assert that the runtime exposes this import
from sglang.srt.layers.attention.dsa import dsa_indexer  # noqa: F401 - assert that the runtime exposes this import
from models import load
from mi_runtime import operator, MODEL, ROLE

assert (MODEL, ROLE) == (model, role)
assert Path(sglang.__file__).resolve().parent == Path("/sgl-workspace/sglang/python/sglang")
assert Path(flashinfer.__file__).resolve().parent == Path(
    "/opt/sglang/lib/python3.12/site-packages/flashinfer"
)
assert not list(Path("/opt/meta-infer").glob("*/sglang"))
load_plugins()
server = prepare_server_args(plan["argv"][4:])
server.resolve_once()
c = resolving_view(server)
assert c.disaggregation_mode == role and c.page_size == 64
contract, _ = load(model)
spec = gen_sparse_mla_sm120_module()
assert ("-DMI_GLM53_KV=1" in spec.extra_cuda_cflags) == (model == "glm53")
if role == "decode":
    assert c.tp_size == 8 and c.dcp_size == 4
    assert c.speculative_num_draft_tokens == contract.window and c.speculative_algorithm == contract.algorithm
else:
    assert c.tp_size == 4 and c.pp_size == 4
if model == "glm53":
    from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLM  # noqa: F401 - assert that the runtime exposes this import
    from flashinfer.mla._core import _check_sm120_sparse_v32_kv_cache  # noqa: F401 - assert that the runtime exposes this import

    assert c.kv_cache_dtype == "nvfp4"
    assert operator(contract, "kv_cache", "glm_fp4_cache").ROW_BYTES == 464
    sys.path.insert(0, os.environ["METAINFER_INT8_ALL_REDUCE_LIB_DIR"])
    import _metainfer_int8_all_reduce as ext

    assert callable(ext.all_reduce_int8_g128)
    size = ext.buffer_bytes(8192)
    assert size > 0 and size == torch.ops.metainfer.int8_all_reduce_buffer_bytes(8192)
    if role == "prefill":
        assert Path(os.environ["METAINFER_GLM53_FUSED_STRIDED_MQA_BATCH_CONTROL_FILE"]).is_file()
else:
    from sglang.srt.models import hunyuan_v4_vl  # noqa: F401 - assert that the runtime exposes this import

    torch.ops.load_library(os.environ["METAINFER_HY4_IHC_LIB_PATH"])
    assert operator(contract, "quantization", "silu_fp8").silu_and_mul_quantize_fp8
    if role == "decode":
        from sglang.srt.speculative import dfly_worker_v2  # noqa: F401 - assert that the runtime exposes this import
    else:
        assert Path(os.environ["METAINFER_HY4_PREFILL_FUSED_INDEXER_CONTROL_FILE"]).is_file()
        assert c.schedule_policy == "uniboost" and c.uniboost_gamma == 10
print("PASS", model, role, sglang.__file__, flashinfer.__file__, spec.name, c.speculative_algorithm)
