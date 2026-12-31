"""Resolve actual SGLang model hooks with a mounted local config, no server."""

import os
import sys

sys.path.insert(0, "/app")
from metainfer.plan import parser, resolve

role = sys.argv[1]
args = ["--model", "hy4", "--role", role, "--interface", "eth0", "--ib", "mlx5_0"]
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
assert c.page_size == 64
if role == "decode":
    assert c.speculative_algorithm == "DFLY" and c.speculative_num_draft_tokens == 5
    assert c.tp_size == 8 and c.dcp_size == 4
else:
    assert c.schedule_policy == "uniboost" and c.uniboost_gamma == 10
    assert c.pp_size == 4 and c.tp_size == 4
print(
    "PASS:",
    role,
    c.tp_size,
    c.pp_size,
    c.schedule_policy,
    c.speculative_algorithm,
    c.speculative_num_draft_tokens,
)
