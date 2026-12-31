"""Resolve actual SGLang model hooks with a mounted local config, no server."""

import os
import sys

sys.path.insert(0, "/app")
from metainfer.plan import parser, resolve

role = sys.argv[1]
args = ["--model", "glm53", "--role", role, "--interface", "eth0", "--ib", "mlx5_0"]
if role == "prefill":
    args += ["--rank", "0", "--prefill-host", "192.0.2.10", "--host", "192.0.2.10"]
else:
    args += ["--host", "192.0.2.12"]
plan = resolve(parser().parse_args(args))
env = plan["env"]
os.environ.update(env)
sys.path.insert(0, os.environ["PYTHONPATH"])
from sglang.srt.plugins import load_plugins
from sglang.srt.server_args import prepare_server_args
from sglang.srt.arg_groups.model_override_base import resolving_view

load_plugins()
server = prepare_server_args(plan["argv"][4:])
server.resolve_once()
c = resolving_view(server)
assert c.disaggregation_mode == role
assert c.kv_cache_dtype == "nvfp4"
assert c.speculative_algorithm == "EAGLE" and c.speculative_num_draft_tokens == 4
if role == "decode":
    assert c.tp_size == 8 and c.dcp_size == 4
else:
    assert c.pp_size == 4 and c.tp_size == 4
import hashlib
import json
from pathlib import Path
import torch
import flashinfer
import sglang
from sglang.kernels.ops.kvcache.glm_fp4_cache import ROW_BYTES

assert ROW_BYTES == 464
for module in [flashinfer, sglang]:
    assert Path(module.__file__).resolve().is_relative_to(os.environ["PYTHONPATH"]), module.__file__
    print(module.__file__)
sys.path.insert(0, os.environ["METAINFER_INT8_ALL_REDUCE_LIB_DIR"])
import _metainfer_int8_all_reduce

assert _metainfer_int8_all_reduce.buffer_bytes(8192) > 0
manifest = json.loads(Path("/app/glm53-public.json").read_text())
for path, steps in manifest.items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == steps[-1]["output_sha256"], path
print("PASS:", role, c.tp_size, c.pp_size, c.speculative_algorithm, ROW_BYTES, len(manifest))
from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLM
from sglang.srt.layers.attention import dsa_backend  # noqa: F401 - assert that the runtime exposes this import
from sglang.srt.layers.attention.dsa import dsa_indexer  # noqa: F401 - assert that the runtime exposes this import
from flashinfer.mla._core import _check_sm120_sparse_v32_kv_cache
from flashinfer.mla._sparse_mla_sm120._api import _packed_kv_page_block_size, _MODEL_TYPE_GLM_NSA
from flashinfer.jit.mla import gen_sparse_mla_sm120_module

cache = torch.empty((2, 64, 464), device="cuda", dtype=torch.uint8)
assert _check_sm120_sparse_v32_kv_cache(cache, glm_fp4=True) is cache
assert _packed_kv_page_block_size(cache, model_type=_MODEL_TYPE_GLM_NSA, name="glm") == 64
try:
    _check_sm120_sparse_v32_kv_cache(cache[..., :432], glm_fp4=True)
except ValueError:
    pass
else:
    raise AssertionError("GLM accepted HY4 layout")
spec = gen_sparse_mla_sm120_module()
assert "glm_fp4" in spec.name
assert all(
    Path(p).is_file() and Path(p).resolve().is_relative_to(os.environ["PYTHONPATH"]) for p in spec.sources
)
print("PASS:", GlmMoeDsaForCausalLM.__name__, spec.name, len(spec.sources), "JIT sources")
