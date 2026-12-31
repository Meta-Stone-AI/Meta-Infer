"""Exercise both sparse MLA adapters on SM120 without loading model weights.

With the repository mounted read-only, run this file using the Python in
base.lock. Pass --baseline to compare the original checkout to the new tree.
"""

import argparse
import importlib.util
import os
from pathlib import Path
import sys

import torch


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def exercise(root, inputs):
    name = "sparse_mla_prefill_sm120"
    module = load(root / "models/glm53/patches/sglang/kernels/ops/attention" / f"{name}.py")
    paged = module.sparse_mla_paged_attention
    forward = module.sparse_mla_prefill
    key = "METAINFER_GLM53_ENABLE_SPARSE_MLA_PREFILL"
    outputs = []
    os.environ[key] = "1"
    for q, kv, idx, lengths, expected in inputs:
        out, lse = paged(q, kv, idx, lengths, None, 512, 1 / 24, None, None, None)
        flat = forward(q, kv, idx, lengths, 64, 656, 128, 512, 64, 1 / 24, None)
        torch.cuda.synchronize()
        assert out.shape == (128, 1, 16, 512) and lse is None
        assert flat.shape == (128, 16, 512) and torch.isfinite(flat).all()
        assert torch.equal(out[:, 0], flat)
        if expected is not None:
            assert torch.equal(flat, expected.expand_as(flat))
        outputs.extend([out, flat])
    assert forward(q[:64], kv, idx[:64], lengths[:64], 64, 656, 128, 512, 64, 1 / 24, None) is None
    assert forward(q, kv, idx, lengths, 64, 464, 128, 512, 64, 1 / 24, None) is None
    os.environ[key] = "0"
    assert paged(q, kv, idx, lengths, None, 512, 1 / 24, None, None, None) is None
    assert forward(q, kv, idx, lengths, 64, 656, 128, 512, 64, 1 / 24, None) is None
    assert module._DIAG["used"] == len(outputs)
    print(f"PASS {name}: {len(outputs)} dispatches, 4 expected declines")
    return outputs


def cases():
    q = torch.ones(128, 16, 576, device="cuda", dtype=torch.bfloat16)
    idx = torch.arange(64, device="cuda", dtype=torch.int32).repeat(128, 1)
    lengths = torch.full((128,), 64, device="cuda", dtype=torch.int32)
    scales = torch.tensor([1.0, 0.5, 0.25, 0.125], device="cuda")
    rows = torch.ones(64, 512, device="cuda")
    rope = torch.zeros(64, 64, device="cuda", dtype=torch.bfloat16)

    def pack(rows, rope):
        return torch.cat(
            [
                rows.to(torch.float8_e4m3fn).view(torch.uint8),
                scales.view(torch.uint8).expand(64, -1),
                rope.view(torch.uint8),
            ],
            dim=-1,
        ).unsqueeze(0)

    mixed = lengths.clone()
    mixed[::2] = 31
    expected = scales.repeat_interleave(128).bfloat16()
    for n in (lengths, mixed):
        yield q, pack(rows, rope), idx, n, expected
        yield torch.randn_like(q), pack(torch.randn_like(rows), torch.randn_like(rope)), idx, n, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    print(torch.cuda.get_device_name(), torch.__version__)
    torch.manual_seed(42)
    inputs = list(cases())
    before = exercise(args.baseline, inputs) if args.baseline else None
    after = exercise(Path(__file__).resolve().parents[2], inputs)
    if before:
        assert all(torch.equal(x, y) for x, y in zip(before, after, strict=True))
        print("PASS: baseline and current adapters are bitwise identical")
