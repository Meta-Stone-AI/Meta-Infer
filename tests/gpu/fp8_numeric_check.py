"""Compare shipped HY4 Prefill FP8 kernels against their BF16 references on SM120."""

import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

from sglang.srt.layers.activation import SiluAndMul
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.models import hy4_prefill_alignment as alignment

from metainfer_kernels.quantization.silu_fp8 import silu_and_mul_quantize_fp8 as fused
from sglang.srt.distributed.device_communicators import quantized_collectives as qcomm


def compare(name, candidate, baseline, rank, rows):
    candidate, baseline = candidate.float(), baseline.float()
    assert torch.isfinite(candidate).all()
    error = candidate - baseline
    relative_l2 = (error.norm() / baseline.norm()).item()
    cosine = F.cosine_similarity(candidate.flatten(), baseline.flatten(), dim=0).item()
    print(
        json.dumps(
            dict(
                path=name,
                rank=rank,
                rows=rows,
                relative_l2=relative_l2,
                cosine=cosine,
                max_abs=error.abs().max().item(),
            )
        ),
        flush=True,
    )
    assert relative_l2 <= 0.065 and cosine >= 0.997, (name, relative_l2, cosine)


def sample(rows, width, device):
    tensor = torch.randn(rows, width, device=device, dtype=torch.bfloat16)
    tensor[0].zero_()
    tensor[1].mul_(8)
    return tensor


def load_weight(root, index, name, device):
    full = "model.layers.10." + name + ".weight"
    with safe_open(root / index[full], framework="pt", device=str(device)) as source:
        w = source.get_tensor(full)
    assert w.dtype == torch.bfloat16, (full, w.dtype)
    return w


@torch.inference_mode()
def main():
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == 4
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    logging.basicConfig(level=logging.INFO)
    torch.manual_seed(20261210 + rank)
    root = Path("/model")
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    if rank == 0:
        o_proj = load_weight(root, index, "self_attn.o_proj", device)
        gate = load_weight(root, index, "mlp.shared_experts.gate_proj", device)
        up = load_weight(root, index, "mlp.shared_experts.up_proj", device)
        down = load_weight(root, index, "mlp.shared_experts.down_proj", device)
        fused_gate = torch.cat((gate, up))
        layer = SimpleNamespace(weight=o_proj)
        mlp = SimpleNamespace(layer_id=10, shared_experts=SimpleNamespace(act_fn=SiluAndMul()))
        token = alignment.ARM.set(alignment.FLAGS["all"])
        try:
            for rows in (896, 913):
                inputs = sample(rows, o_proj.shape[1], device)
                compare(
                    "o_proj",
                    alignment.PrefillProjection().apply(layer, inputs),
                    F.linear(inputs, o_proj),
                    rank,
                    rows,
                )
                assert hasattr(layer, "_hy4_alignment_fp8")
                inputs = sample(rows, gate.shape[1], device)
                reference = F.linear(mlp.shared_experts.act_fn(F.linear(inputs, fused_gate)), down)
                compare(
                    "shared_w8a8_and_fusion",
                    alignment.shared_forward(mlp, inputs, fused_gate, down),
                    reference,
                    rank,
                    rows,
                )
                assert alignment.USE_FUSED_SHARED
                assert "combo shared FP8 fusion" in alignment._seen_paths
                activation = sample(rows, fused_gate.shape[0], device)
                q, scale = fused(activation)
                ref_q, ref_scale = sglang_per_token_quant_fp8(mlp.shared_experts.act_fn(activation))
                assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
                assert torch.equal(scale, ref_scale)
                print(
                    json.dumps(
                        dict(
                            path="fused_activation",
                            rank=rank,
                            rows=rows,
                            bitwise_equal=True,
                        )
                    ),
                    flush=True,
                )
        finally:
            alignment.ARM.reset(token)

    group = SimpleNamespace(
        world_size=world,
        rank_in_group=rank,
        all_to_all_single=dist.all_to_all_single,
        reduce_scatter_tensor=dist.reduce_scatter_tensor,
    )
    for rows in (896, 913):
        inputs = sample(rows * world, 6144, device)
        reference = torch.empty((rows, 6144), dtype=inputs.dtype, device=device)
        result = torch.empty_like(reference)
        dist.reduce_scatter_tensor(reference, inputs)
        assert qcomm.reduce_scatter_rows(group, result, inputs, "cp_rs")
        compare("cp_fp8_reduce_scatter", result, reference, rank, rows)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
