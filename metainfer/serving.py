"""Serving API usable by the CLI and by an embedding control plane."""

from engine import select
from models import load

from .worker import environment


def serve_plan(request, *, single=True, adapters=select):
    model, profile = load(request.model)
    role = request.role or "standalone"
    model.validate(role, single)
    name = profile.get("engine", "sglang")
    runtime = environment(model, role) if single else {}
    plan = adapters(name).plan(request, model, profile, runtime)
    plan["engine"] = name
    return plan
