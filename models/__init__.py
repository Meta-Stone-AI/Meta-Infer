"""Engine-independent model contracts. Profiles contain deployment tuning."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import import_module
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# An image exposes only profiles selected by its build variant.
PROFILES = None if (ROOT.parent / ".git").exists() else ROOT.parent / "profiles"


@dataclass(frozen=True)
class Signature:
    architectures: tuple[str, ...]
    model_types: tuple[str, ...]
    layers: int
    hidden: int | None
    quant: str
    required_metadata: tuple[tuple[str, str | bool | int], ...] = ()


@dataclass(frozen=True)
class Model:
    name: str
    kv_bytes: int | None
    algorithm: str | None
    window: int | None
    roles: tuple[str, ...]
    operators: tuple[str, ...]
    single: bool = True
    signature: Signature | None = None
    worker_plan: Callable[[object, "Model", dict, dict], dict] | None = None
    before_worker: Callable[[dict, dict], None] | None = None
    role_overlays: tuple[str, ...] = ()

    def validate(self, role, single):
        if single and not self.single:
            raise ValueError(f"{self.name} is not available in this build")
        if role not in self.roles:
            raise ValueError(f"{self.name} requires --role " + " or ".join(self.roles))


@cache
def _packages():
    """Read lightweight model declarations once, never import checkpoint code."""
    entries = {}
    for init in sorted(ROOT.glob("*/__init__.py")):
        package = init.parent
        if not re.fullmatch(r"[a-z][a-z0-9_]*", package.name) or package.is_symlink() or init.is_symlink():
            raise ValueError(f"invalid model package: {package}")
        module = import_module(f".{package.name}", __name__)
        if hasattr(module, "MODEL") == hasattr(module, "MODELS"):
            raise ValueError(f"{package} must declare exactly one of MODEL or MODELS")
        variants = (module.MODEL,) if hasattr(module, "MODEL") else module.MODELS
        if not isinstance(variants, (tuple, list)) or not variants:
            raise ValueError(f"expected a nonempty sequence in {package}")
        for model in variants:
            if not isinstance(model, Model) or not re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", model.name):
                raise ValueError(f"invalid model declaration in {package}")
            if model.name in {"native", "shared", "pd"} or model.name in entries:
                raise ValueError(f"duplicate or reserved model name: {model.name}")
            entries[model.name] = (model, package)
    return entries


def registry():
    return {name: model for name, (model, _) in _packages().items()}


def package_path(name):
    return _packages()[name][1]


def profile_path(name):
    if name not in _packages():
        raise ValueError(f"Unknown model: {name}")
    folder = PROFILES if PROFILES is not None and PROFILES.is_dir() else _packages()[name][1] / "profiles"
    return folder / f"{name}.json"


def profile_paths():
    """List available profiles in deployment ID order."""
    return tuple(path for name in sorted(_packages()) if (path := profile_path(name)).is_file())


def load(name):
    model = registry().get(name)
    if model is None:
        raise ValueError(f"Unknown model: {name}")
    from metainfer.env import validate_profile

    profile = json.loads(profile_path(name).read_text())
    for role in profile["roles"].values():
        validate_profile(role["env"])
        for settings in role.get("rank_env", {}).values():
            validate_profile(settings)
    return model, profile
