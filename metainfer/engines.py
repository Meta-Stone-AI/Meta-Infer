"""Backwards-compatible SGLang command helper."""

from engine import select


def adapter(profile):
    driver = select(profile.get("engine", "sglang"))
    from engine.sglang.command import sglang

    return sglang, driver.check
