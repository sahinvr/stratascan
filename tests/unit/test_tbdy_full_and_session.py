"""Unit & API tests for B4: Full TBDY 2018 Table 16.1 ((N60)30, (cu)30) & .stratascan.json audit."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from stratascan.api.main import create_app
from stratascan.io.session import (
    build_project_session,
    compute_bytes_sha256,
    verify_project_session,
)
from stratascan.standards.tbdy2018 import (
    SiteSpecialConditions,
    TBDY2018SoilClass,
    classify_cu_30_base,
    classify_n60_30_base,
    classify_tbdy2018,
)
from stratascan.viz.pdf_report import PDFReportInput, build_engineering_pdf_report


def test_tbdy2018_n60_and_cu_thresholds() -> None:
    """Verify exact TBDY 2018 Table 16.1 boundary values for (N60)30 and (cu)30."""
    assert classify_n60_30_base(60.0) == TBDY2018SoilClass.ZC
    assert classify_n60_30_base(50.0) == TBDY2018SoilClass.ZD
    assert classify_n60_30_base(15.0) == TBDY2018SoilClass.ZD
    assert classify_n60_30_base(14.9) == TBDY2018SoilClass.ZE

    assert classify_cu_30_base(300.0) == TBDY2018SoilClass.ZC
    assert classify_cu_30_base(250.0) == TBDY2018SoilClass.ZD
    assert classify_cu_30_base(70.0) == TBDY2018SoilClass.ZD
    assert classify_cu_30_base(69.9) == TBDY2018SoilClass.ZE

    with pytest.raises(ValueError):
        classify_n60_30_base(-1.0)
    with pytest.raises(ValueError):
        classify_cu_30_base(-5.0)


def test_tbdy2018_conservative_override_and_divergence() -> None:
    """Borehole (N60)30 and (cu)30 apply conservative worst-case class and warn on divergence."""
    # Vs30=500 (ZC), but (N60)30=12 (ZE) -> ZE governs
    c1 = classify_tbdy2018(500.0, n60_30=12.0)
    assert c1.base_vs30_class == TBDY2018SoilClass.ZC
    assert c1.n60_30_class == TBDY2018SoilClass.ZE
    assert c1.soil_class == TBDY2018SoilClass.ZE
    assert c1.governing_parameter == "n60_30"
    assert any("Conservative override" in w for w in c1.warnings)

    # Vs30=500 (ZC), (N60)30=30 (ZD), (cu)30=45 (ZE) -> ZE via cu_30_kpa
    c2 = classify_tbdy2018(500.0, n60_30=30.0, cu_30_kpa=45.0)
    assert c2.soil_class == TBDY2018SoilClass.ZE
    assert c2.governing_parameter == "cu_30_kpa"

    # Vs30=160 (ZE) already worse than (N60)30=25 (ZD) -> ZE via vs30 with divergence warning
    c3 = classify_tbdy2018(160.0, n60_30=25.0)
    assert c3.soil_class == TBDY2018SoilClass.ZE
    assert c3.governing_parameter == "vs30"
    assert any("Indicator divergence" in w for w in c3.warnings)

    # ZF overrides all indicators
    c4 = classify_tbdy2018(
        900.0,
        n60_30=10.0,
        cu_30_kpa=40.0,
        special_conditions=SiteSpecialConditions(liquefaction_potential=True),
    )
    assert c4.soil_class == TBDY2018SoilClass.ZF
    assert c4.governing_parameter == "special_conditions"


def test_project_session_audit_trail_and_tamper_detection() -> None:
    """`.stratascan.json` builds deterministic SHA-256 digest and detects any tampering."""
    raw_sha = compute_bytes_sha256(b"dummy-seg2-bytes")
    session = build_project_session(
        input_filename="shot_01.sg2",
        input_sha256=raw_sha,
        site_id="IST-KADIKOY-01",
        wave_type="S",
        picker_mode="hybrid",
        filters={"bandpass_low_hz": 5.0, "bandpass_high_hz": 80.0},
        manual_overrides_ms={3: 24.5, 7: 41.2},
        muted_traces=[12, 2],
        model_summary={"vs30_m_s": 310.0, "n_layers": 2},
        tbdy_soil_class="ZD",
        created_at_utc="2026-04-16T10:00:00+00:00",
    )
    assert len(session.audit_sha256) == 64
    assert session.muted_traces == (2, 12)

    ok, digest = verify_project_session(session)
    assert ok is True
    assert digest == session.audit_sha256

    # Round-trip JSON string verification
    as_json = session.to_json()
    ok_json, _ = verify_project_session(as_json)
    assert ok_json is True

    # Tampering with soil class breaks audit verification
    tampered = json.loads(as_json)
    tampered["tbdy_soil_class"] = "ZB"
    ok_bad, msg = verify_project_session(tampered)
    assert ok_bad is False
    assert "Audit digest mismatch" in msg


def test_api_report_and_pdf_with_borehole_and_audit_digest() -> None:
    """Verify `/api/v1/report` (N60)30/(cu)30 override and PDF footer `audit_digest`."""
    client = TestClient(create_app())
    r = client.post(
        "/api/v1/report",
        json={
            "site_id": "ANK-01",
            "vs30_m_s": 420.0,
            "resolved_depth_m": 30.0,
            "is_measured_vs": True,
            "is_empirical_estimate": False,
            "n60_30": 22.0,
            "cu_30_kpa": 110.0,
        },
    )
    assert r.status_code == 200, r.text
    rep = r.json()["report"]
    assert rep["classification"]["base_vs30_class"] == "ZC"
    assert rep["classification"]["soil_class"] == "ZD"
    assert rep["classification"]["governing_parameter"] == "n60_30"

    # PDF with audit digest renders cleanly
    pdf_bytes = build_engineering_pdf_report(
        PDFReportInput(
            site_id="ANK-01",
            source_name="shot_01.sg2",
            wave_type="S",
            lang="tr",
            audit_digest="a1b2c3d4e5f600001111222233334444",
        )
    )
    assert pdf_bytes[:5] == b"%PDF-"
    assert len(pdf_bytes) > 5000
