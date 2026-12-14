"""Decoupled FastAPI backend for StrataScan."""

from __future__ import annotations

from stratascan.api.main import app, create_app

__all__ = ["app", "create_app"]
