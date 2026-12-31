"""Validate online FP8 projections for the local GLM Loop stage and NextN draft."""

import json
import logging
import os


logger = logging.getLogger(__name__)

ATTENTION_ENV = "METAINFER_GLM54_ENABLE_ONLINE_FP8_ATTENTION"
SHARED_ENV = "METAINFER_GLM54_ENABLE_ONLINE_FP8_SHARED_EXPERTS"


def attention_enabled() -> bool:
    return os.environ.get(ATTENTION_ENV) == "1"


def shared_enabled() -> bool:
    return os.environ.get(SHARED_ENV) == "1"


def _dynamic_fp8_config(enabled: bool):
    if not enabled:
        return None
    from sglang.srt.layers.quantization.fp8 import Fp8Config

    return Fp8Config(
        is_checkpoint_fp8_serialized=False,
        activation_scheme="dynamic",
    )


def attention_config():
    return _dynamic_fp8_config(attention_enabled())


def shared_config():
    return _dynamic_fp8_config(shared_enabled())


def _rank_metadata(parallel):
    if parallel is None:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
    return {name: int(getattr(parallel, name)) for name in ("pp_rank", "tp_rank", "attn_cp_rank")}


def _scale_of(projection):
    scale = getattr(projection, "weight_scale", None)
    if scale is None:
        scale = getattr(projection, "weight_scale_inv", None)
    return scale


def _config_signature(method):
    config = getattr(method, "quant_config", None)
    return (
        getattr(config, "is_checkpoint_fp8_serialized", None),
        getattr(config, "activation_scheme", None),
    )


def _check_projection(path, projection, report, errors):
    import torch
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

    method = getattr(projection, "quant_method", None)
    if not isinstance(method, Fp8LinearMethod):
        errors.append(f"{path}: expected Fp8LinearMethod, got {type(method).__name__}")
        return
    if _config_signature(method) != (False, "dynamic"):
        errors.append(f"{path}: expected online dynamic FP8 config, got {_config_signature(method)}")
    weight = getattr(projection, "weight", None)
    scale = _scale_of(projection)
    if weight is None or weight.numel() == 0:
        errors.append(f"{path}: missing FP8 weight")
        return
    if scale is None or scale.numel() == 0:
        errors.append(f"{path}: missing FP8 weight scale")
        return
    if weight.dtype is not torch.float8_e4m3fn:
        errors.append(f"{path}: expected float8_e4m3fn weight, got {weight.dtype}")
    if scale.dtype is not torch.float32:
        errors.append(f"{path}: expected float32 weight scale, got {scale.dtype}")
    else:
        if not bool(torch.isfinite(scale).all().item()):
            errors.append(f"{path}: non-finite weight scale")
        if not bool((scale > 0).all().item()):
            errors.append(f"{path}: non-positive weight scale")
    report["checked_projections"] += 1
    report["weight_dtypes"].add(str(weight.dtype))
    report["scale_dtypes"].add(str(scale.dtype))


def _new_report(kind, attention, shared, parallel):
    return {
        "kind": kind,
        "attention_enabled": attention,
        "shared_enabled": shared,
        "attention_layers": 0,
        "shared_layers": 0,
        "checked_projections": 0,
        "alias_layers": 0,
        "unique_stored_projections": 0,
        "weight_dtypes": set(),
        "scale_dtypes": set(),
        "rank": _rank_metadata(parallel),
    }


def _finish_report(report, errors):
    if errors:
        raise RuntimeError("GLM54 online FP8 post-load validation failed: " + "; ".join(errors[:20]))
    report["weight_dtypes"] = sorted(report["weight_dtypes"])
    report["scale_dtypes"] = sorted(report["scale_dtypes"])
    report["status"] = "PASS"
    logger.info("GLM54_ONLINE_FP8_POSTLOAD %s", json.dumps(report, sort_keys=True))
    return report


def _same_storage(left, right):
    return (
        left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
        and left.storage_offset() == right.storage_offset()
    )


def _check_alias(path, projection, source, errors):
    if projection is source:
        errors.append(f"{path}: alias projection module was collapsed into its source")
        return
    for name in ("weight", "weight_scale", "weight_scale_inv"):
        left = getattr(projection, name, None)
        right = getattr(source, name, None)
        if (left is None) != (right is None):
            errors.append(f"{path}.{name}: alias/source presence mismatch")
            continue
        if left is None:
            continue
        if left.shape != right.shape or left.dtype != right.dtype:
            errors.append(f"{path}.{name}: alias/source shape or dtype mismatch")
        if not _same_storage(left, right):
            errors.append(f"{path}.{name}: alias/source storage is not shared")
    left_method = getattr(projection, "quant_method", None)
    right_method = getattr(source, "quant_method", None)
    if _config_signature(left_method) != _config_signature(right_method):
        errors.append(f"{path}: alias/source FP8 config mismatch")


def _projection_pairs(layer, source, path, attention, shared):
    if attention:
        yield path + ".self_attn.q_b_proj", layer.self_attn.q_b_proj, source.self_attn.q_b_proj
        yield path + ".self_attn.o_proj", layer.self_attn.o_proj, source.self_attn.o_proj
    if shared:
        yield (
            path + ".mlp.shared_experts.gate_up_proj",
            layer.mlp.shared_experts.gate_up_proj,
            source.mlp.shared_experts.gate_up_proj,
        )
        yield (
            path + ".mlp.shared_experts.down_proj",
            layer.mlp.shared_experts.down_proj,
            source.mlp.shared_experts.down_proj,
        )


def validate_model(model, *, parallel=None):
    """Validate exactly the effective slots owned by this target PP stage."""
    attention = attention_enabled()
    shared = shared_enabled()
    if not (attention or shared):
        return None
    report = _new_report("target", attention, shared, parallel)
    errors = []
    start = int(model.start_layer)
    end = int(model.end_layer)
    layout = model.loop_layout
    if end <= start or end > int(layout.effective_layers):
        errors.append(f"invalid local effective slot range [{start}, {end})")
        return _finish_report(report, errors)
    report["local_slots"] = [start, end]
    dense = int(model.first_k_dense_replace)
    expected_shared = sum(slot >= dense for slot in range(start, end))
    local_aliases = tuple((slot, source) for slot, source in layout.alias_pairs if start <= slot < end)
    report["alias_pairs"] = [list(pair) for pair in local_aliases]

    for slot in range(start, end):
        layer = model.layers[slot]
        path = f"model.layers.{slot}"
        attn = getattr(layer, "self_attn", None)
        if attention:
            report["attention_layers"] += 1
            if not hasattr(attn, "q_b_proj"):
                errors.append(f"{path}: MLA q_b_proj is absent")
            else:
                _check_projection(path + ".self_attn.q_b_proj", attn.q_b_proj, report, errors)
                _check_projection(path + ".self_attn.o_proj", attn.o_proj, report, errors)
        shared_experts = getattr(getattr(layer, "mlp", None), "shared_experts", None)
        expects_shared = slot >= dense
        if shared and expects_shared:
            report["shared_layers"] += 1
            if shared_experts is None:
                errors.append(f"{path}: expected shared experts are absent")
            else:
                _check_projection(
                    path + ".mlp.shared_experts.gate_up_proj",
                    shared_experts.gate_up_proj,
                    report,
                    errors,
                )
                _check_projection(
                    path + ".mlp.shared_experts.down_proj",
                    shared_experts.down_proj,
                    report,
                    errors,
                )

    for slot, source_slot in local_aliases:
        if not start <= source_slot < end:
            errors.append(f"alias {slot}<-{source_slot}: source is outside this PP stage")
            continue
        layer = model.layers[slot]
        source = model.layers[source_slot]
        report["alias_layers"] += 1
        for path, projection, source_projection in _projection_pairs(
            layer, source, f"model.layers.{slot}", attention, shared
        ):
            _check_alias(path, projection, source_projection, errors)

    expected_attention = end - start if attention else 0
    expected_shared = expected_shared if shared else 0
    expected_projections = 2 * (expected_attention + expected_shared)
    if report["attention_layers"] != expected_attention:
        errors.append("local attention layer count mismatch")
    if report["shared_layers"] != expected_shared:
        errors.append("local shared-expert layer count mismatch")
    if report["checked_projections"] != expected_projections:
        errors.append(f"local projection count {report['checked_projections']} != {expected_projections}")
    expected_aliases = len(local_aliases)
    if report["alias_layers"] != expected_aliases:
        errors.append("local alias layer count mismatch")
    duplicate_projections = expected_aliases * 2 * (int(attention) + int(shared))
    report["unique_stored_projections"] = report["checked_projections"] - duplicate_projections
    return _finish_report(report, errors)


def validate_nextn_model(decoder, *, parallel=None):
    """Validate the separately loaded one-layer EAGLE/NextN draft."""
    attention = attention_enabled()
    shared = shared_enabled()
    if not (attention or shared):
        return None
    report = _new_report("nextn", attention, shared, parallel)
    errors = []
    attn = getattr(decoder, "self_attn", None)
    shared_experts = getattr(getattr(decoder, "mlp", None), "shared_experts", None)
    if attention:
        report["attention_layers"] = 1
        if not hasattr(attn, "q_b_proj"):
            errors.append("model.decoder: NextN MLA q_b_proj is absent")
        else:
            _check_projection("model.decoder.self_attn.q_b_proj", attn.q_b_proj, report, errors)
            _check_projection("model.decoder.self_attn.o_proj", attn.o_proj, report, errors)
    if shared:
        report["shared_layers"] = 1
        if shared_experts is None:
            errors.append("model.decoder: NextN shared experts are absent")
        else:
            _check_projection(
                "model.decoder.mlp.shared_experts.gate_up_proj",
                shared_experts.gate_up_proj,
                report,
                errors,
            )
            _check_projection(
                "model.decoder.mlp.shared_experts.down_proj",
                shared_experts.down_proj,
                report,
                errors,
            )
    report["unique_stored_projections"] = report["checked_projections"]
    expected = 2 * (int(attention) + int(shared))
    if report["checked_projections"] != expected:
        errors.append(f"NextN projection count {report['checked_projections']} != {expected}")
    return _finish_report(report, errors)
