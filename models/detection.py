"""Match local checkpoint metadata without importing checkpoint code or probing GPUs."""

import json
from pathlib import Path

from . import Signature, registry


# Explicit-only profiles do not participate in automatic checkpoint detection.
SIGNATURES = {name: model.signature for name, model in registry().items() if model.signature is not None}


def _read(directory: str) -> dict:
    path = Path(directory) / "config.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"cannot read checkpoint config {path}: {exc}") from exc
    if not isinstance(config, dict) or not config:
        raise ValueError("config.json must contain a nonempty object")
    return config


def _quant(config: dict) -> str | None:
    """Recognize weight formats only. A KV cache dtype is not a weight format."""
    q = config.get("quantization_config")
    if q is None:
        return None
    if not isinstance(q, dict):
        return "unknown"
    method = str(q.get("quant_method", "")).lower()
    algo = str(q.get("quant_algo", "")).lower()
    fmt = str(q.get("format", "")).lower()
    if method in {"modelopt", "modelopt_fp4", "modelopt_fp8"}:
        default = {"modelopt_fp4": "nvfp4", "modelopt_fp8": "fp8"}.get(method)
        if algo and default and algo != default:
            return "unknown"
        return algo or default
    if method in {"compressed-tensors", "compressed_tensors", ""}:
        if fmt == "nvfp4-pack-quantized":
            return "nvfp4"
        groups = q.get("config_groups")
        if (
            isinstance(groups, dict)
            and groups
            and all(
                isinstance(group, dict) and group.get("format") == "nvfp4-pack-quantized"
                for group in groups.values()
            )
        ):
            return "nvfp4"
    if method in {"", "fp8", "mxfp8"} and q.get("weight_block_size") == [32, 32]:
        return "mxfp8" if str(q.get("scale_fmt", "")).lower() == "ue8m0" else "unknown"
    return method or algo or fmt or None


def _mismatch(config: dict, spec: Signature, *, strict: bool) -> str | None:
    """Automatic selection needs evidence. Explicit profiles can fill missing fields."""
    text = config.get("text_config")
    if text is None:
        text = {}
    if not isinstance(text, dict):
        return "invalid text_config"
    required = spec.required_metadata
    # Profiles sharing the same architecture need version evidence even when
    # explicitly selected, as their checkpoint tensors are not interchangeable.
    strict = strict or bool(required)
    arch = config.get("architectures", text.get("architectures"))
    kind = config.get("model_type", text.get("model_type"))
    if arch is not None:
        if not isinstance(arch, list) or len(arch) != 1 or arch[0] not in spec.architectures:
            return "unsupported or ambiguous architecture"
    elif strict and kind is None:
        return "missing architecture and model_type"
    if kind is not None and kind not in spec.model_types:
        return "incompatible model_type"
    if strict and arch == ["DeepseekV4ForCausalLM"] and kind is None:
        return "missing DeepSeek V4.1 model_type"

    if spec.model_types == ("glm_loop",):
        # GLM-5.3 has the same dimensions. Require the actual loop layout and
        # the mixed-precision export, even when the profile was explicit.
        if config.get("architectures") != list(spec.architectures) or config.get("model_type") != "glm_loop":
            return "missing GLM Loop architecture or model_type"
        for key, expected in (
            ("num_hidden_layers", spec.layers),
            ("hidden_size", spec.hidden),
            ("loop_prelude_layers", 26),
            ("loop_layers", 28),
            ("loop_coda_layers", 24),
            ("loop_cycles", 2),
        ):
            if type(text.get(key)) is not int or text[key] != expected:
                return f"expected text_config.{key}={expected}"
        for source in (config, text) if "quantization_config" in text else (config,):
            quant = source.get("quantization_config")
            if (
                not isinstance(quant, dict)
                or quant.get("quant_method") != spec.quant
                or quant.get("quant_algo") != "MIXED_PRECISION"
            ):
                return "expected modelopt_mixed MIXED_PRECISION weights"

    for key, expected in required:
        value = config.get(key)
        if type(value) is not type(expected) or value != expected:
            return f"expected {key}={expected}"
    for key, expected in (("num_hidden_layers", spec.layers), ("hidden_size", spec.hidden)):
        value = text.get(key, config.get(key))
        if expected is not None and (strict or value is not None) and value != expected:
            return f"expected {key}={expected}"
    formats = {_quant(config), _quant(text)} - {None}
    if not formats and strict:
        return "missing weight quantization"
    if formats and formats != {spec.quant}:
        return f"expected {spec.quant} weight quantization"
    return None


def detect(path: str) -> tuple[str | None, str]:
    """Return a unique deployment profile, or let the upstream engine decide."""
    if not (Path(path) / "config.json").is_file():
        return None, "no local config.json"
    config = _read(path)
    matches = []
    reasons = set()
    for name, spec in SIGNATURES.items():
        reason = _mismatch(config, spec, strict=True)
        if reason is None:
            matches.append(name)
        else:
            reasons.add(reason)
    if len(matches) == 1:
        return matches[0], "matched checkpoint architecture, dimensions and quantization"
    if matches:
        return None, "ambiguous optimized profiles"
    reasons.discard("unsupported or ambiguous architecture")
    reasons.discard("incompatible model_type")
    return None, "no optimized profile: " + (", ".join(sorted(reasons)) or "unsupported architecture")


def validate_checkpoint(name: str, path: str) -> None:
    """Reject contradictory metadata for an explicitly selected profile."""
    if name not in registry():
        raise ValueError(f"unknown profile {name}")
    config = _read(path)
    if name not in SIGNATURES:
        return
    reason = _mismatch(config, SIGNATURES[name], strict=False)
    if reason:
        raise ValueError(f"checkpoint incompatible with {name}: {reason}")
