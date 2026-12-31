"""Process-local dispatch. This module runs before torch and driver imports."""

import os

from metainfer.env import getenv
from metainfer.worker import environment, validate_worker

__all__ = ["MODEL", "ROLE", "HY4", "PREFILL", "operator", "environment", "validate_worker"]

MODEL = getenv("METAINFER_MODEL")
ROLE = getenv("METAINFER_ROLE")
HY4 = MODEL == "hy4"
PREFILL = ROLE == "prefill"


def operator(model, family, module):
    """Lazy kernel access for adapters that don't import SGLang."""
    from importlib import import_module

    if model.name != MODEL or family not in model.operators or not module.isidentifier():
        raise ValueError(f"unsupported operator for {model.name}: {family}.{module}")
    return import_module(f"metainfer_kernels.{family}.{module}")


if MODEL is not None or ROLE is not None:
    validate_worker(os.environ)
