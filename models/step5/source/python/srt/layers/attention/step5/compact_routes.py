"""Only enable compact IDs for a validated Step5 physical expert map."""

import torch

from .compact import compact


def eligible(x, sf, ids, weights, world, h, k):
    return (
        world == 4
        and h == 4096
        and k == 8
        and x.shape == (2464, 2048)
        and sf.shape == (2464, 256)
        and ids.shape == weights.shape == (2464, 8)
        and x.element_size() == sf.element_size() == 1
        and ids.dtype == torch.int32
        and weights.dtype == torch.float32
        and all(v.is_contiguous() for v in (x, sf, ids, weights))
        and torch.cuda.get_device_capability(x.device) == (12, 0)
    )


def pack16(x, sf, ids, weights):
    buf = torch.empty((2464, 2352), device=x.device, dtype=torch.uint8)
    compact(buf, (x, sf, ids, weights), True, False)
    return buf


def unpack_full(buf):
    assert buf.shape == (9856, 2352)
    x = buf.new_empty((9856, 2048))
    sf = buf.new_empty((9856 * 256,))
    ids = buf.new_empty((9856, 8), dtype=torch.int32)
    weights = buf.new_empty((9856, 8), dtype=torch.float32)
    result = x, sf, ids, weights
    compact(buf, result, False, True)
    return result
