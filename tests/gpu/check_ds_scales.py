"""Exercise both DeepSeek CP8 attention projections on a single SM120 device."""

import json

import torch
from flashinfer import block_scale_interleave
from sglang.srt.layers.cp.cp_decode_attn_tp import CpDecodeAttnTpContext
from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
from sglang.srt.layers.quantization.fp8_utils import _b12x_or_cutlass_mxfp8_linear


def ones(shape):
    return torch.ones(shape, device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)


def swizzle(exponents):
    # One scale per 32x32 block becomes one UE8M0 byte per row and 32 K values.
    return block_scale_interleave(exponents.repeat_interleave(32, dim=0).contiguous()).contiguous()


def check_projection(kind, n, k, dim):
    layer = kind.__new__(kind)
    torch.nn.Module.__init__(layer)
    layer.input_size_per_partition, layer.output_size_per_partition = k, n
    layer.use_decode_attn_tp = False
    exponents = torch.randint(127, 130, (n // 32, k // 32), device="cuda", dtype=torch.uint8)
    full = {
        "weight": ones((n, k)),
        "weight_scale_inv": torch.exp2(exponents.float() - 127),
        "weight_scale_inv_swizzled": swizzle(exponents),
    }
    for key, tensor in full.items():
        setattr(layer, key, torch.nn.Parameter(tensor, requires_grad=False))

    def pointers():
        return tuple(getattr(layer, key).data_ptr() for key in full)

    original = pointers()
    for rank in range(8):
        # Select the rank locally. Use the installed activation, cache and restoration logic.
        ctx = CpDecodeAttnTpContext.__new__(CpDecodeAttnTpContext)
        ctx.decode_tp_size, ctx.decode_tp_rank, ctx._slice_cache = 8, rank, {}
        ctx.set_decode_attn_tp = lambda batch: setattr(ctx, "use_decode_attn_tp", batch)
        local = exponents.chunk(8, dim=dim)[rank].contiguous()
        expected = swizzle(local)
        graph = torch.cuda.CUDAGraph()
        replayed = torch.empty_like(expected)
        with ctx.maybe_use_decode_attn_tp(True, [layer]):
            sf = layer.weight_scale_inv_swizzled
            if not sf.is_contiguous() or not torch.equal(sf, expected):
                raise AssertionError(f"{kind.__name__} rank {rank} MXFP8 scale mismatch")
            cached = pointers()
            rows, width = 128, layer.weight.shape[1]
            a_scale = block_scale_interleave(
                torch.full((rows, width // 32), 127, dtype=torch.uint8, device="cuda")
            )
            result = _b12x_or_cutlass_mxfp8_linear(
                ones((rows, width)),
                layer.weight,
                weight_scale=sf,
                input_scale=a_scale,
                output_dtype=torch.bfloat16,
            )
            # Each block contributes 32 copies of an exact power of two.
            sums = torch.exp2(local.float() - 127).sum(1).repeat_interleave(32) * 32
            torch.testing.assert_close(result, sums.bfloat16().expand(rows, -1), rtol=0, atol=0)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                replayed.copy_(sf)
        with ctx.maybe_use_decode_attn_tp(False, [layer]):
            if pointers() != original or layer.weight.shape != (n, k):
                raise AssertionError(f"{kind.__name__} rank {rank} failed to restore prefill")
        with ctx.maybe_use_decode_attn_tp(True, [layer]):
            if pointers() != cached:
                raise AssertionError(f"{kind.__name__} rank {rank} changed captured addresses")
            replayed.zero_()
            graph.replay()
            if not torch.equal(replayed, expected):
                raise AssertionError(f"{kind.__name__} rank {rank} CUDA graph replay mismatch")
    return {"shape": [n, k], "axis": dim, "ranks": 8, "scale_bytes_per_rank": expected.numel()}


@torch.no_grad()
def main():
    torch.manual_seed(1219)
    projections = {
        "wq_b": check_projection(ColumnParallelLinear, 32768, 1280, 0),
        "wo_b": check_projection(RowParallelLinear, 5120, 8192, 1),
    }
    torch.cuda.synchronize()
    print(json.dumps({"projections": projections, "graph_replays": 16, "status": "pass"}))


if __name__ == "__main__":
    main()
