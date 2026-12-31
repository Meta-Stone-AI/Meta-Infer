"""Engine-independent packed KV writes. The caller owns memory and the CUDA stream."""

from dataclasses import dataclass
from importlib import import_module
from typing import Callable

from .layout import layout_for


@dataclass(frozen=True)
class CacheWriter:
    """Bind once before running decode. Slots use global token numbers."""

    row_bytes: int
    world: int
    rank: int
    store: Callable

    def write(self, cache, slots, latent, rope):
        if cache.shape[-1] != self.row_bytes or cache.element_size() != 1:
            raise ValueError("packed cache row width mismatch")
        if not cache.device == slots.device == latent.device == rope.device:
            raise ValueError("cache and inputs must be on the same device")
        self.store(cache, slots, latent, rope, dcp_size=self.world, dcp_rank=self.rank)


def bind_writer(model, role, rank, *, load=import_module):
    """Resolve the exact implementation used by the SGLang compatibility links."""
    layout = layout_for(model.name, role, kv_bytes=model.kv_bytes)
    world = layout.dcp_size
    if not 0 <= rank < world:
        raise ValueError("rank outside KV group")
    module = {"hy4": "hy4_nvfp4_kv", "glm53": "glm_fp4_cache"}[model.name]
    kernel = load(f"metainfer_kernels.kv_cache.{module}")
    if model.kv_bytes != kernel.ROW_BYTES:
        raise ValueError("model and kernel disagree on KV layout")
    return CacheWriter(model.kv_bytes, world, rank, kernel.store_rows)
