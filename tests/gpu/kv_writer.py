"""Compare four independent rank writes with a replicated reference, without SGLang."""

import sys
import torch
from mi_runtime.cache import bind_writer
from models import registry

torch.manual_seed(42)
for name in ("hy4", "glm53"):
    model = registry()[name]
    slots = torch.tensor([0, 64, 65, 66, 67, 131, 257, 510, 511, 512, 513], device="cuda")
    latent = torch.randn((len(slots), 512), device="cuda", dtype=torch.bfloat16)
    rope = torch.randn((len(slots), 64), device="cuda", dtype=torch.bfloat16)
    full = torch.full((768, model.kv_bytes), 93, device="cuda", dtype=torch.uint8)
    bind_writer(model, "prefill", 0).write(full, slots, latent, rope)
    assert (full[0] == 93).all() and (full[64] != 93).any()
    for rank in range(4):
        local = torch.full_like(full[rank::4], 93, memory_format=torch.contiguous_format)
        bind_writer(model, "decode", rank).write(local, slots, latent, rope)
        assert torch.equal(local, full[rank::4]), (name, rank)
    print(name, "PASS", model.kv_bytes, "bytes per row")
assert "sglang" not in sys.modules
