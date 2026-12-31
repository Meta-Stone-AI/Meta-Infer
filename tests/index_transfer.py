"""CPU regression for the installed Mooncake sender. No network or GPU needed."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

if len(sys.argv) == 1 and Path("/runtimes/pd").is_dir():
    from metainfer.__main__ import activate

    activate("glm53")

path = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path("/sgl-workspace/sglang/python/sglang/srt/disaggregation/mooncake/conn.py")
)
tree = ast.parse(path.read_text())
manager = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MooncakeKVManager")
methods = {"maybe_send_extra", "dsa_index_k_dcp_entries", "_is_generic_kvcache_state_type"}
manager.body = [n for n in manager.body if isinstance(n, ast.FunctionDef) and n.name in methods]
manager.bases = []
state_names = {
    n.attr
    for n in ast.walk(tree)
    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "StateType"
}
StateType = NS(**{s: s for s in state_names})
replicated = next(
    n
    for n in tree.body
    if isinstance(n, ast.Assign)
    and isinstance(n.targets[0], ast.Name)
    and n.targets[0].id == "_REPLICATED_STATE_TYPES"
)
exec(compile(ast.Module(body=[replicated, manager], type_ignores=[]), str(path), "exec"))

_mi_model = "glm53"
KVPoll = NS(Failed="failed")
np = NS(array=lambda x, dtype: list(x), int32=int)
get_parallel = lambda: NS(enable_kv_cache_sharding=False)
get_memory = lambda: NS(enable_unified_memory=False)
align_window_tails = lambda args, src, dst: src
sender = globals()[manager.name]()
sender.attn_tp_size = 1
sender.is_mla_backend = True
sender.request_status = {1: "active"}
sender.kv_args = NS(
    state_types=["DSA"],
    state_data_ptrs=[[1]],
    state_item_lens=[[8448]],
    state_dim_per_tensor=[],
    state_layer_ids=[],
)
peer = NS(
    requires_dcp_relayout=True,
    dst_attn_tp_size=2,
    dst_state_data_ptrs=[[2]],
    dst_state_item_lens=[[8448]],
    dst_state_dim_per_tensor=[],
    dst_state_layer_ids=[],
)
assert sender.dsa_index_k_dcp_entries(peer) is None
for length, cached, expected in [(1044089, 0, 16314), (16384, 15616, 12), (256, 0, 4)]:
    pages = (length + 63) // 64 - cached // 64
    assert pages == expected
    for rank in range(4):
        sender._send_kvcache_generic = Mock(return_value=0)
        src, dst = list(range(4, 4 + pages)), list(range(40, 40 + pages))
        req = NS(dst_state_indices=[dst], room=1, mooncake_session_id=rank)
        assert sender.maybe_send_extra(req, [src], None, peer) == 0
        sender._send_kvcache_generic.assert_called_once()
        call = sender._send_kvcache_generic.call_args.kwargs
        assert call["prefill_data_indices"] == src and call["dst_data_indices"] == dst
    print("PASS full suffix pages", length, cached, expected)
