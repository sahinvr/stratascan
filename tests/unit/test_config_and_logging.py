"""Unit tests for application configuration and structured logging."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from stratascan.config import Settings, get_settings
from stratascan.logging import configure_logging, get_logger


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings should expose sensible typed defaults without a `.env` file."""
    for key in (
        "STRATASCAN_ENV",
        "STRATASCAN_LOG_LEVEL",
        "STRATASCAN_LOG_FORMAT",
        "STRATASCAN_MAX_UPLOAD_MB",
        "STRATASCAN_MAX_PDF_IMAGE_MB",
        "STRATASCAN_MODELS_DIR",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.env == "development"
    assert settings.log_level == "INFO"
    assert settings.log_format == "console"
    assert settings.sample_data_dir == Path("data/sample")
    assert settings.models_dir == Path("models")
    assert settings.max_upload_mb == 25
    assert settings.max_pdf_image_mb == 5.0
    assert "http://localhost:8501" in settings.cors_origins


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables with `STRATASCAN_` prefix should override defaults."""
    monkeypatch.setenv("STRATASCAN_ENV", "production")
    monkeypatch.setenv("STRATASCAN_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("STRATASCAN_LOG_FORMAT", "json")
    monkeypatch.setenv("STRATASCAN_MAX_UPLOAD_MB", "50")
    monkeypatch.setenv("STRATASCAN_MAX_PDF_IMAGE_MB", "8.5")

    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.env == "production"
        assert settings.log_level == "DEBUG"
        assert settings.log_format == "json"
        assert settings.max_upload_mb == 50
        assert settings.max_pdf_image_mb == 8.5
    finally:
        get_settings.cache_clear()


def test_settings_validation_bounds() -> None:
    """Invalid configuration values should raise Pydantic ValidationError."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_upload_mb=0)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_pdf_image_mb=0.0)  # type: ignore[call-arg]


@pytest.mark.parametrize("log_format", ["console", "json"])
def test_configure_logging_and_emit(
    log_format: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Structured logger should configure cleanly and emit events in both formats."""
    configure_logging(level="INFO", log_format=log_format)  # type: ignore[arg-type]
    assert logging.getLogger().level == logging.INFO

    log = get_logger("stratascan.test")
    log.info("unit_test_event", trace_count=24)

    captured = capsys.readouterr()
    assert "unit_test_event" in captured.err
    assert "24" in captured.err
