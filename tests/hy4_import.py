"""Import role-specific extensions without loading a checkpoint."""

import sys
import os
import pathlib
import importlib
import json
import hashlib
import torch

role = sys.argv[1]
root = pathlib.Path("/opt/meta-infer/hy4-" + role)
sys.path.insert(0, "/app")
sys.path.insert(0, str(root))
env = json.loads(pathlib.Path("/app/profiles/hy4.json").read_text())["roles"][role]["env"]
os.environ.update(env)
manifest = json.loads(pathlib.Path("/app/hy4-public.json").read_text())
for name, steps in manifest.items():
    assert hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest() == steps[-1]["output_sha256"], name
torch.ops.load_library(os.environ["METAINFER_HY4_IHC_LIB_PATH"])
print(torch.ops.hpc.fuse_ihc_pre)
modules = [
    "sglang",
    "sglang.srt.models.hunyuan_v4_vl",
    "sglang.srt.layers.attention.dsa.dsa_indexer",
    "sglang.srt.layers.attention.dsa_backend",
    "sglang.kernels.ops.kvcache.hy4_nvfp4_kv",
]
if role == "decode":
    modules.extend(
        [
            "sglang.srt.speculative.dfly_worker_v2",
            "sglang.srt.models.hunyuan_v4_dfly",
            "sglang.srt.layers.quantization.compressed_tensors.schemes.hy4_b12x_decode",
        ]
    )
else:
    modules.extend(["sglang.srt.models.hy4_nvfp4_packed_cp", "sglang.srt.layers.attention.dsa.fused_sm120"])
for name in modules:
    m = importlib.import_module(name)
    assert pathlib.Path(m.__file__).is_relative_to(root), m.__file__
    print("PASS:", name)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

assert SpeculativeAlgorithm.from_string("DFLY").is_dfly()
print("PASS:", role, len(manifest), "verified targets")
