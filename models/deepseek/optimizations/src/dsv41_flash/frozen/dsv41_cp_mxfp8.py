"""Versioned CP optimization policy; control is read only at CP layer0 boundaries."""
import hashlib, importlib.util, json
from pathlib import Path
from sglang.srt.runtime_context import get_parallel
_ROOT=Path("/opt/meta-infer/dsv41/mxfp8")
_MODE="diagnostic"
_POLICY=None
_SHA=None

def _refresh(layer):
    global _MODE,_POLICY,_SHA
    if layer.layer_id != 0 and _POLICY is not None:
        return
    control=json.loads((_ROOT/"control.json").read_text())
    requested=control["policy_sha256"]
    if requested != _SHA:
        path=_ROOT/"policy.py"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==requested
        spec=importlib.util.spec_from_file_location("metainfer_cp_policy_"+requested, path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        _POLICY=module;_SHA=requested
        folder=Path("/tmp/metainfer-cp-evidence");folder.mkdir(exist_ok=True)
        with (folder/f"loader-rank{get_parallel().attn_cp_rank}.jsonl").open("a") as f:
            f.write(json.dumps(dict(policy_sha256=_SHA,mode=control["mode"]))+"\n")
    _MODE=control["mode"]

def eligible(layer,x):
    _refresh(layer)
    if _MODE=="diagnostic":
        _POLICY.diagnose(layer,x)
        return False
    return _MODE=="candidate" and _POLICY.eligible(layer,x)

def run(layer,x,batch,input_ids,input_ids_global):
    assert _MODE=="candidate"
    return _POLICY.run(layer,x,batch,input_ids,input_ids_global)
