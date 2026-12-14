"""Decoupled FastAPI backend for StrataScan."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi import FastAPI

__all__ = ["app", "create_app"]


def __getattr__(name: str) -> FastAPI | Any:
    """Lazily expose `app` and `create_app` without instantiating FastAPI on schema import."""
    if name in ("app", "create_app"):
        from stratascan.api import main as _main

        return getattr(_main, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
