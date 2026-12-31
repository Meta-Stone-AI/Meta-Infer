"""One engine per process. An adapter owns planning and preflight, not the API."""

from typing import Protocol


class Adapter(Protocol):
    def plan(self, request, model, profile, runtime: dict) -> dict: ...
    def check(self, argv: list[str]) -> list[str] | None: ...


def select(name: str) -> Adapter:
    if name == "sglang":
        from . import sglang

        return sglang
    raise ValueError(f"unsupported engine: {name}")
