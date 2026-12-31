"""Validate the unquantized dense and shared expert projections of HY4.1 Flash."""

import torch


def runtime_weights(weights, config):
    shapes = {}
    for i, kind in enumerate(config.mlp_layer_types):
        dense = kind == "dense"
        prefix = f"model.layers.{i}.mlp." + ("" if dense else "shared_experts.")
        rows = config.intermediate_size if dense else config.moe_intermediate_size * config.n_shared_experts
        for proj in ("gate", "up", "down"):
            shape = (rows, config.hidden_size)
            shapes[f"{prefix}{proj}_proj.weight"] = shape[::-1] if proj == "down" else shape
    pending = set(shapes)
    for name, value in weights:
        if name in shapes:
            if name not in pending or value.dtype != torch.bfloat16 or tuple(value.shape) != shapes[name]:
                raise ValueError(f"Expected a unique BF16 projection {name} with shape {shapes[name]}")
            pending.remove(name)
        yield name, value
    if pending:
        raise ValueError(f"Missing HY4.1 Flash projections: {sorted(pending)[:4]}")
