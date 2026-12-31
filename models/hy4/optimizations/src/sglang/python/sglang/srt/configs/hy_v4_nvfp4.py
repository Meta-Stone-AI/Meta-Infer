"""Validate the pinned community Hy4 target with an unquantized DFLY2 draft."""

import hashlib
import json
import os
import struct
from functools import lru_cache
from pathlib import Path


_CONFIG_SHA256 = "b8bf182395d2762124311446308bc0d7e3581e6bb777634224fd6961d24132e7"
_INDEX_SHA256 = "2c1d132fd7f42f3de258015a24133b035295e573d4031b56907230f2869b16fc"
_DRAFT_SHARD = "model-dfly.safetensors"


@lru_cache(maxsize=1)
def _verified_quantization_config(checkpoint):
    config = (checkpoint / "config.json").read_bytes()
    index = (checkpoint / "model.safetensors.index.json").read_bytes()
    if (
        hashlib.sha256(config).hexdigest() != _CONFIG_SHA256
        or hashlib.sha256(index).hexdigest() != _INDEX_SHA256
    ):
        raise ValueError("Hy4 NVFP4 requires the pinned community checkpoint")

    weights = json.loads(index)["weight_map"]
    names = {name for name in weights if name.startswith("model.dfly_layers.")}
    if len(names) != 82 or any(weights[name] != _DRAFT_SHARD for name in names):
        raise ValueError("Hy4 NVFP4 checkpoint has an unexpected DFLY2 weight index")

    with (checkpoint / _DRAFT_SHARD).open("rb") as shard:
        (size,) = struct.unpack("<Q", shard.read(8))
        if size > 1 << 20:
            raise ValueError("Hy4 DFLY2 safetensors header is too large")
        header = json.loads(shard.read(size))
    header.pop("__metadata__", None)
    if header.keys() != names or any(
        tensor["dtype"] != "BF16" for tensor in header.values()
    ):
        raise ValueError("Hy4 NVFP4 requires an unquantized BF16 DFLY2 draft")
    return json.loads(config)["quantization_config"]


def uses_unquantized_hy4_nvfp4_draft(quantization_config):
    """Use the BF16 draft only when the supplied target config matches its checkpoint."""
    if os.getenv("METAINFER_HY4_ENABLE_NVFP4_BF16_DRAFT") != "1":
        return False
    return quantization_config == _verified_quantization_config(Path("/model"))
