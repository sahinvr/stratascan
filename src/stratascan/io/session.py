"""Verifiable `.stratascan.json` project session manifest and SHA-256 audit trail.

Captures a tamper-evident snapshot of an engineering session:
- Input file name and raw byte SHA-256 digest
- Wave type, picker mode, and preprocessing filter settings
- Manual pick overrides (ms) and muted channel indices
- Modeled velocity profile summary and TBDY 2018 soil class
- Canonical JSON SHA-256 `audit_sha256` digest verifiable offline or embedded in PDF footers
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from stratascan import __version__


def compute_bytes_sha256(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def _canonical_body_sha256(body: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 over sorted canonical JSON excluding `audit_sha256`."""
    payload = {k: v for k, v in body.items() if k != "audit_sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ProjectSession(BaseModel):
    """Tamper-evident `.stratascan.json` geotechnical project audit manifest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0"
    stratascan_version: str = __version__
    created_at_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    site_id: str = "SITE-01"
    input_filename: str
    input_sha256: str
    wave_type: str = "P"
    picker_mode: str = "hybrid"
    filters: dict[str, Any] = Field(default_factory=dict)
    manual_overrides_ms: dict[str, float] = Field(default_factory=dict)
    muted_traces: tuple[int, ...] = ()
    model_summary: dict[str, Any] = Field(default_factory=dict)
    tbdy_soil_class: str | None = None
    audit_sha256: str = ""

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize session manifest as deterministic JSON text."""
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, indent=indent)


def build_project_session(
    *,
    input_filename: str,
    input_sha256: str,
    site_id: str = "SITE-01",
    wave_type: str = "P",
    picker_mode: str = "hybrid",
    filters: dict[str, Any] | None = None,
    manual_overrides_ms: dict[int, float] | dict[str, float] | None = None,
    muted_traces: tuple[int, ...] | list[int] = (),
    model_summary: dict[str, Any] | None = None,
    tbdy_soil_class: str | None = None,
    created_at_utc: str | None = None,
) -> ProjectSession:
    """Construct a signed `ProjectSession` with canonical `audit_sha256` digest."""
    overrides_norm = (
        {str(k): float(v) for k, v in manual_overrides_ms.items()}
        if manual_overrides_ms
        else {}
    )
    muted_norm = tuple(sorted({int(i) for i in muted_traces}))
    body: dict[str, Any] = {
        "schema_version": "1.0",
        "stratascan_version": __version__,
        "created_at_utc": created_at_utc or datetime.now(UTC).isoformat(),
        "site_id": site_id,
        "input_filename": input_filename,
        "input_sha256": input_sha256,
        "wave_type": wave_type,
        "picker_mode": picker_mode,
        "filters": dict(filters) if filters else {},
        "manual_overrides_ms": overrides_norm,
        "muted_traces": list(muted_norm),
        "model_summary": dict(model_summary) if model_summary else {},
        "tbdy_soil_class": tbdy_soil_class,
    }
    digest = _canonical_body_sha256(body)
    return ProjectSession(
        schema_version=body["schema_version"],
        stratascan_version=body["stratascan_version"],
        created_at_utc=body["created_at_utc"],
        site_id=body["site_id"],
        input_filename=body["input_filename"],
        input_sha256=body["input_sha256"],
        wave_type=body["wave_type"],
        picker_mode=body["picker_mode"],
        filters=body["filters"],
        manual_overrides_ms=body["manual_overrides_ms"],
        muted_traces=muted_norm,
        model_summary=body["model_summary"],
        tbdy_soil_class=body["tbdy_soil_class"],
        audit_sha256=digest,
    )


def verify_project_session(session: ProjectSession | dict[str, Any] | str) -> tuple[bool, str]:
    """Verify integrity of a `.stratascan.json` manifest against its `audit_sha256`.

    Returns `(is_valid, expected_or_mismatch_message)`.
    """
    if isinstance(session, str):
        parsed = ProjectSession.model_validate_json(session)
    elif isinstance(session, dict):
        parsed = ProjectSession.model_validate(session)
    else:
        parsed = session

    raw_body = parsed.model_dump(mode="json")
    expected = _canonical_body_sha256(raw_body)
    if parsed.audit_sha256 != expected:
        return (
            False,
            f"Audit digest mismatch: stored={parsed.audit_sha256[:12]}... "
            f"!= computed={expected[:12]}...",
        )
    return True, expected
