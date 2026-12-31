"""Rank-local copies for Step5's calibrated SM120 decode path only."""
import ctypes
import functools
import hashlib
import json
import logging
import os
from pathlib import Path

import torch

_DIR = Path(__file__).resolve().parent
_OFFSETS = (1, 2, 4, 7, 3, 5, 6, 1)
_ENABLED = os.environ.get("METAINFER_STEP5_ENABLE_EXPERT_BALANCING") == "1"


@functools.lru_cache(maxsize=1)
def _lib():
    lib = ctypes.CDLL(str(_DIR / "step5_balance.so.cuda"))
    call = lib.balance
    call.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    call.restype = ctypes.c_int
    return call


@functools.lru_cache(maxsize=1)
def _plan():
    raw = (_DIR / "step5_placement.json").read_bytes()
    obj = json.loads(raw)
    extra = obj["extra"]
    if obj["version"] != 1 or extra not in (4, 8) or tuple(obj["offsets"]) != _OFFSETS[:extra]:
        raise ValueError("Step5 replica plan is incompatible with the CUDA kernel")
    logging.getLogger(__name__).info(
        "Step5 EP8 balance plan %s, %s extra experts/rank, %s layers",
        hashlib.sha256(raw).hexdigest(), extra, len(obj["slots"]),
    )
    return obj


def layout(slots):
    if len(slots) != 8:
        raise ValueError("Expected 8 EP ranks")
    extra = len(slots[0])
    if extra not in (4, 8):
        raise ValueError("Expected 4 or 8 extra experts")
    width = 44 + extra
    mapping, table = [], []
    for rank, chosen in enumerate(slots):
        if len(chosen) != extra or len(set(chosen)) != extra or not set(chosen) <= set(range(44)):
            raise ValueError("Each physical replica must map to a different expert on its source")
        # Keep native local locations. Reorder bits only inside the occupancy masks.
        order = list(chosen) + [i for i in range(44) if i not in chosen]
        for i in range(44):
            k = order.index(i)
            home = rank * width + i
            dst = (rank ^ _OFFSETS[k]) * width + 44 + k if k < extra else home
            table.append(home | (dst << 10) | (k << 20))
            mapping.append((home, dst) if dst != home else (home,))
    if sorted(slot for pair in mapping for slot in pair) != list(range(8 * width)):
        raise ValueError("Replica plan has a hole or collision")
    return mapping, table


class ReplicaMap:
    def __init__(self, slots, device, dynamic=True):
        self.extra = len(slots[0])
        self.mapping, encoded = layout(slots)
        self.table = torch.tensor(encoded, device=device, dtype=torch.int32)
        self.fn = _lib()
        self.dynamic = dynamic

    def remap(self, ids):
        if ids.ndim != 2 or ids.shape[1] != 8 or ids.dtype != torch.int32:
            raise ValueError("Expected [rows,8] int32 Step5 routes")
        if not ids.is_cuda or ids.device != self.table.device:
            raise ValueError("Expert map and routes must share a CUDA device")
        ids = ids.contiguous()
        result = torch.empty_like(ids)
        if ids.numel():
            rc = self.fn(
                ids.data_ptr(), result.data_ptr(), self.table.data_ptr(), ids.numel(),
                self.extra, int(self.dynamic), torch.cuda.current_stream(ids.device).cuda_stream,
            )
            if rc:
                raise RuntimeError(f"Step5 route balancing launch failed with CUDA error {rc}")
        return result


def setup(moe, dims, parallel, runner, weight):
    if not _ENABLED or not (moe.use_nvfp4_experts or (moe.layer_id in (88,89,90) and not moe.keep_bf16_experts)):
        return None
    from sglang.srt.runtime_context import get_exec
    conf = get_exec().moe
    geometry = (parallel.nnodes, parallel.tp_size, parallel.pp_size, parallel.attn_dp_size,
                parallel.attn_tp_size, parallel.moe_ep_size)
    if (dims != (352, 8, 4096, 1536) or geometry != (1, 8, 1, 1, 8, 8)
            or runner != "flashinfer_cutlass" or weight.device.type != "cuda"
            or torch.cuda.get_device_capability(weight.device) != (12, 0)):
        return None
    if conf.enable_eplb or conf.ep_num_redundant_experts:
        raise ValueError("The Step5 balance plan owns physical expert IDs")
    plan = _plan()
    slots = plan["slots"].get(str(moe.layer_id))
    if slots is None:
        return None
    if len(slots[0]) != plan["extra"]:
        raise ValueError("Replica count mismatch")
    return ReplicaMap(slots, weight.device, os.environ.get("METAINFER_STEP5_EXPERT_BALANCE_HOME_ONLY") != "1")


def loader(model, name, param, shard):
    module = model.get_submodule(name.rsplit(".experts.", 1)[0])
    mapper = module.balance_map
    if mapper is None:
        def native(idx, value):
            param.weight_loader(param, value, name, shard_id=shard, expert_id=idx)
        return native

    def store(idx, value):
        for physical in mapper.mapping[idx]:
            # The native loader uses global IDs for activation scales and local
            # slices for packed values, weight scales and tensor multipliers.
            module.experts._weight_loader_physical(
                param, value, name, shard_id=shard, expert_id=physical
            )
    return store


def attest(model):
    """Record a digest for every primary and secondary on sampled layers."""
    if not _ENABLED:
        return
    layers = sorted(int(i) for i in _plan()["slots"])
    check = {layers[0], layers[len(layers)//2], layers[-1], 88,89,87}
    for idx in layers:
        moe = model.get_submodule(f"model.layers.{idx}.moe")
        mp = moe.balance_map
        if mp is None:
            raise ValueError(f"Missing active replica plan on layer {idx}")
        if idx not in check:
            continue
        experts = moe.experts
        rank = experts._expert_storage_rank
        params = dict(experts.named_parameters(recurse=False))
        keys = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale",
                "w13_weight_scale_2", "w2_weight_scale_2", "w13_input_scale", "w2_input_scale")
        if idx >= 88:
            keys=("w13_weight","w2_weight","w13_weight_scale_inv","w2_weight_scale_inv")
        digests = {}
        for logical, pair in enumerate(mp.mapping):
            if len(pair) != 2:
                continue
            for loc in pair:
                local = experts._map_global_expert_id_to_local_expert_id(loc)
                if local < 0:
                    continue
                h = hashlib.sha256()
                for key in keys:
                    param = params[key]
                    glob = getattr(param, "_sglang_require_global_experts", False)
                    if param.shape[0] != (8 if glob else 1)*(44+mp.extra):
                        raise ValueError(f"Unexpected physical shape for {key} {param.shape}")
                    row = param.detach()[loc if glob else local]
                    h.update(row.contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
                digests[logical] = h.hexdigest()
        log_dir = Path("/var/log/meta-infer")
        (log_dir / f"experts-{idx}-{rank}.json").write_text(json.dumps(digests))
