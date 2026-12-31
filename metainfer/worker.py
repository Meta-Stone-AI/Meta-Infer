"""Build and validate worker settings without consulting the launcher process environment."""


def validate_layout(model, role, *, kv_bytes, page_size, dcp_size):
    """Shared by the launch planner and the CPU reference layout."""
    widths = {"hy4": 432, "glm53": 464}
    if model not in widths or role not in ("prefill", "decode"):
        raise ValueError(f"unsupported cache layout: {model}/{role}")
    for key, value, required in (
        ("kv_bytes", kv_bytes, widths[model]),
        ("page_size", page_size, 64),
        ("dcp_size", dcp_size, 4 if role == "decode" else 1),
    ):
        if type(value) is not int or value != required:
            raise ValueError(f"{model}/{role} requires {key}={required}, got {value}")


def environment(model, role):
    # Never reuse a compiled 432-byte KV kernel on a 464-byte input.
    model.validate(role, single=True)
    cache = f"/tmp/mi-single/{model.name}/{role}"
    env = dict(
        METAINFER_MODEL=model.name,
        METAINFER_ROLE=role,
        FLASHINFER_WORKSPACE_BASE=cache,
        TRITON_CACHE_DIR=cache + "/triton",
        SGLANG_CACHE_DIR=cache + "/sglang",
        TORCH_EXTENSIONS_DIR=cache + "/torch",
        TVM_FFI_CACHE_DIR=cache + "/ffi",
        XDG_CACHE_HOME=cache + "/xdg",
    )
    if model.kv_bytes is not None:
        env["METAINFER_KV_ROW_BYTES"] = str(model.kv_bytes)
    validate_worker(env)
    return env


def validate_worker(env):
    """Reject a partial or inconsistent selection before importing engine patches."""
    from models import registry

    model = registry().get(env.get("METAINFER_MODEL"))
    if model is None:
        raise ValueError("missing or unknown METAINFER_MODEL")
    role = env.get("METAINFER_ROLE")
    model.validate(role, single=True)
    if model.kv_bytes is not None:
        if str(model.kv_bytes) != env.get("METAINFER_KV_ROW_BYTES"):
            raise ValueError("METAINFER_KV_ROW_BYTES does not match the selected model")
        if role in ("prefill", "decode"):
            validate_layout(
                model.name, role, kv_bytes=model.kv_bytes, page_size=64, dcp_size=4 if role == "decode" else 1
            )
