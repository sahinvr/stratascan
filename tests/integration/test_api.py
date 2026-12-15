"""Integration tests for all StrataScan FastAPI v1 endpoints and centralized error handling."""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from stratascan.api.main import create_app
from stratascan.config import Settings
from stratascan.modeling.refraction import forward_refraction_traveltimes

SAMPLE_SEGY_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "sample" / "sample_refraction_24ch.sgy"
)


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Reusable FastAPI TestClient backed by httpx."""
    settings = Settings(_env_file=None, env="test", log_level="WARNING")  # type: ignore[call-arg]
    app = create_app(settings=settings)
    return TestClient(app, raise_server_exceptions=False)


def test_health_endpoint(client: TestClient) -> None:
    """GET /health should report ok, model_name without exposing host paths, and CORS headers."""
    resp = client.get("/health", headers={"Origin": "http://localhost:8501"})
    assert resp.status_code == 200
    assert "X-Request-ID" in resp.headers
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:8501"
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "first_break_lgbm_p.txt"
    assert "model_path" not in body
    assert body["environment"] == "test"


def test_pick_endpoint_sample_and_manual_override(client: TestClient) -> None:
    """POST /api/v1/pick on bundled sample SEG-Y should detect dead trace and apply HIL override."""
    resp = client.post(
        "/api/v1/pick",
        json={
            "source": "sample",
            "manual_overrides_ms": {"3": 33.5},
            "include_waveforms": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["n_traces"] == 24
    assert body["dead_trace_indices"] == [11]
    assert len(body["picks"]) == 24
    assert body["raw_traces"] is not None
    assert body["processed_traces"] is not None
    assert body["ml_probabilities"] is not None

    # Trace 3 manual override respected
    p3 = body["picks"][3]
    assert p3["is_manual_override"] is True
    assert p3["final_pick_ms"] == pytest.approx(33.5)
    assert p3["confidence_level"] == "high"
    assert p3["flagged_reason"] == "manual_hil_override"

    # Trace 11 dead channel flagged
    p11 = body["picks"][11]
    assert p11["final_pick_ms"] is None
    assert p11["flagged_reason"] == "dead_channel"


def test_pick_endpoint_multipart_segy_upload_and_synthetic(client: TestClient) -> None:
    """POST /api/v1/pick should accept multipart SEG-Y file uploads and synthetic JSON requests."""
    segy_bytes = SAMPLE_SEGY_PATH.read_bytes()
    options_json = json.dumps({"filters": {"notch_freq_hz": 50.0, "zero_phase": True}})
    resp = client.post(
        "/api/v1/pick",
        files={"file": ("field_shot.sgy", segy_bytes, "application/octet-stream")},
        data={"options": options_json},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_name"] == "field_shot.sgy"
    assert body["file_format"] == "SEGY"
    assert body["n_traces"] == 24

    # Synthetic JSON mode with custom SH velocity profile and explicit dead channels
    syn_resp = client.post(
        "/api/v1/pick",
        json={
            "source": "synthetic",
            "synthetic": {
                "n_traces": 16,
                "snr_db": 15.0,
                "record_length_s": 0.30,
                "velocities_m_s": [180.0, 360.0, 720.0],
                "thicknesses_m": [4.0, 8.0],
                "dead_trace_indices": [4, 12],
                "seed": 999,
            },
            "muted_traces": [2],
            "manual_overrides_ms": {"2": 25.0, "3": 30.0},
        },
    )
    assert syn_resp.status_code == 200
    syn_body = syn_resp.json()
    assert syn_body["n_traces"] == 16
    assert syn_body["dead_trace_indices"] == [4, 12]
    assert syn_body["muted_trace_indices"] == [2]
    # Muted trace takes precedence over manual override
    assert syn_body["picks"][2]["is_muted"] is True
    assert syn_body["picks"][2]["is_manual_override"] is False
    assert syn_body["picks"][2]["final_pick_ms"] is None
    assert syn_body["picks"][2]["flagged_reason"] == "manual_muted"
    assert syn_body["picks"][3]["is_manual_override"] is True
    assert syn_body["picks"][3]["final_pick_ms"] == pytest.approx(30.0)

    # Validation error when velocities_m_s and thicknesses_m lengths mismatch
    bad_syn = client.post(
        "/api/v1/pick",
        json={
            "source": "synthetic",
            "synthetic": {
                "velocities_m_s": [200.0, 500.0],
                "thicknesses_m": [4.0, 8.0],
            },
        },
    )
    assert bad_syn.status_code == 422


def test_spectrum_endpoint_fft_and_stft(client: TestClient) -> None:
    """POST /api/v1/spectrum should return average FFT power spectra and single-trace STFT."""
    resp = client.post(
        "/api/v1/spectrum",
        json={"source": "sample", "trace_index": 2, "max_freq_hz": 200.0},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["n_traces_used"] == 23
    assert body["spectrogram_trace_index"] == 2
    assert len(body["frequencies_hz"]) == len(body["raw_power_db"])
    assert len(body["frequencies_hz"]) == len(body["processed_power_db"])
    assert len(body["spectrogram_power_db"]) == len(body["spectrogram_frequencies_hz"])
    assert len(body["spectrogram_power_db"][0]) == len(body["spectrogram_times_ms"])


def test_model_endpoint_strict_p_vs_sh_and_empirical_opt_in(client: TestClient) -> None:
    """POST /api/v1/model must separate P-wave Vp from SH measured Vs and flag empirical Vs."""
    offsets = np.arange(2.0, 50.0, 2.0, dtype=np.float64)
    t_p, _, _ = forward_refraction_traveltimes(offsets, (480.0, 1550.0), (5.0,))

    # 1. P-wave default: Vp layers only, vs30 must be None
    resp_p = client.post(
        "/api/v1/model",
        json={
            "offsets_m": offsets.tolist(),
            "pick_times_ms": (t_p * 1000.0).tolist(),
            "wave_type": "P",
            "n_layers": 2,
            "trigger_delay_s": 0.0,
        },
    )
    assert resp_p.status_code == 200
    body_p = resp_p.json()
    assert body_p["wave_type"] == "P"
    assert body_p["n_layers"] == 2
    assert body_p["vs30"] is None
    assert body_p["is_measured_vs"] is False
    assert body_p["is_empirical_estimate"] is False
    assert body_p["layers"][0]["vp_m_s"] == pytest.approx(480.0, rel=0.02)
    assert body_p["layers"][0]["vs_m_s"] is None

    # 2. P-wave with explicit empirical opt-in
    resp_emp = client.post(
        "/api/v1/model",
        json={
            "offsets_m": offsets.tolist(),
            "pick_times_ms": (t_p * 1000.0).tolist(),
            "wave_type": "P",
            "n_layers": 2,
            "trigger_delay_s": 0.0,
            "allow_empirical_vs": True,
            "vp_vs_ratio": 2.0,
        },
    )
    assert resp_emp.status_code == 200
    body_emp = resp_emp.json()
    assert body_emp["is_empirical_estimate"] is True
    assert body_emp["vs30"] is not None
    assert body_emp["vs30"]["is_empirical_estimate"] is True
    assert body_emp["vs30"]["is_measured_vs"] is False

    # 3. SH-wave measured Vs -> directly computes Vs30
    t_sh, _, _ = forward_refraction_traveltimes(offsets, (240.0, 720.0), (6.0,))
    resp_sh = client.post(
        "/api/v1/model",
        json={
            "offsets_m": offsets.tolist(),
            "pick_times_ms": (t_sh * 1000.0).tolist(),
            "wave_type": "SH",
            "n_layers": 2,
            "trigger_delay_s": 0.0,
        },
    )
    assert resp_sh.status_code == 200
    body_sh = resp_sh.json()
    assert body_sh["is_measured_vs"] is True
    assert body_sh["vs30"] is not None
    assert body_sh["vs30"]["is_measured_vs"] is True
    assert body_sh["vs30"]["extrapolated"] is True


def test_report_endpoint_tbdy2018_json_and_markdown(client: TestClient) -> None:
    """POST /api/v1/report should return deterministic TBDY 2018 JSON and Markdown summary."""
    resp = client.post(
        "/api/v1/report",
        json={
            "site_id": "IST-04",
            "layers": [
                {"thickness_m": 10.0, "vs_m_s": 280.0},
                {"thickness_m": 20.0, "vs_m_s": 560.0},
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["report"]["site_id"] == "IST-04"
    assert body["report"]["classification"]["soil_class"] == "ZC"
    assert body["report"]["code_compliance_status"] == "measured_vs_full_30m_compliant"
    assert "IST-04" in body["markdown_summary"]
    assert "**ZC**" in body["markdown_summary"]

    # ZF trigger scenario
    resp_zf = client.post(
        "/api/v1/report",
        json={
            "vs30_m_s": 420.0,
            "special_conditions": {"liquefaction_potential": True},
        },
    )
    assert resp_zf.status_code == 200
    assert resp_zf.json()["report"]["classification"]["soil_class"] == "ZF"
    assert resp_zf.json()["report"]["classification"]["requires_site_specific_study"] is True


def test_centralized_error_handling_400_422_and_500(client: TestClient) -> None:
    """API must return consistent ErrorResponse JSON for 400, 422, and 500 error cases."""
    # 422 schema validation error (mismatched lengths in /api/v1/model)
    r422 = client.post(
        "/api/v1/model",
        json={"offsets_m": [2.0, 4.0, 6.0], "pick_times_ms": [10.0, 20.0]},
    )
    assert r422.status_code == 422
    b422 = r422.json()
    assert b422["error_code"] == "validation_error"
    assert b422["request_id"] is not None

    # 400 unsupported file extension upload
    r400_ext = client.post(
        "/api/v1/pick",
        files={"file": ("bad.csv", b"1,2,3", "text/csv")},
    )
    assert r400_ext.status_code == 400
    assert r400_ext.json()["error_code"] == "unsupported_format"

    # 400 corrupt SEG-Y payload
    r400_corrupt = client.post(
        "/api/v1/pick",
        files={"file": ("corrupt.sgy", b"not-a-segy-file", "application/octet-stream")},
    )
    assert r400_corrupt.status_code == 400
    assert r400_corrupt.json()["error_code"] == "seismic_io_error"

    # 400 out-of-range trace_index in /api/v1/spectrum
    r400_idx = client.post(
        "/api/v1/spectrum",
        json={"source": "sample", "trace_index": 99},
    )
    assert r400_idx.status_code == 400
    assert r400_idx.json()["error_code"] == "bad_request"

    # 500 unhandled exception returns safe JSON without leaking traceback
    app = create_app(Settings(_env_file=None, env="test", log_level="CRITICAL"))  # type: ignore[call-arg]
    assert isinstance(app, FastAPI)

    @app.get("/_boom")
    async def _boom() -> None:
        raise RuntimeError("sensitive internal detail")

    boom_client = TestClient(app, raise_server_exceptions=False)
    r500 = boom_client.get("/_boom")
    assert r500.status_code == 500
    b500 = r500.json()
    assert b500["error_code"] == "internal_server_error"
    assert "sensitive internal detail" not in b500["message"]


def test_real_field_seg2_preset_pick_spectrum_and_gzip(client: TestClient) -> None:
    """Bundled MIT real-field SEG-2 preset must work across /pick (GZip) and /spectrum."""
    resp_pick = client.post(
        "/api/v1/pick",
        json={
            "source": "sample",
            "sample_name": "real_field_seg2",
            "filters": {"zero_phase": False, "notch_freq_hz": 60.0},
            "include_waveforms": True,
        },
        headers={"Accept-Encoding": "gzip"},
    )
    assert resp_pick.status_code == 200
    assert resp_pick.headers.get("content-encoding") == "gzip"
    body = resp_pick.json()
    assert body["source_name"] == "refrapy_ex2_shot1.dat"
    assert body["file_format"] == "SEG2"
    assert body["n_traces"] == 24
    assert body["sampling_rate_hz"] == pytest.approx(4000.0)
    assert body["raw_traces"] is not None
    assert body["processed_traces"] is not None
    assert body["ml_probabilities"] is not None

    # With 50 Hz notch matched to mains interference, picks must be monotonic & MAE <= 3.0 ms
    resp_pick_50 = client.post(
        "/api/v1/pick",
        json={
            "source": "sample",
            "sample_name": "real_field_seg2",
            "filters": {"zero_phase": False, "notch_freq_hz": 50.0},
        },
    )
    assert resp_pick_50.status_code == 200
    body_50 = resp_pick_50.json()
    final_ms_50 = np.asarray(
        [p["final_pick_ms"] for p in body_50["picks"] if p["final_pick_ms"] is not None],
        dtype=np.float64,
    )
    assert final_ms_50.size == 24
    assert np.all(np.diff(final_ms_50) >= -1e-6)
    gt_ms = np.array(
        [
            5.067, 23.665, 38.416, 52.205, 64.069, 68.559, 70.589, 72.620,
            74.651, 80.103, 81.385, 82.989, 83.550, 84.111, 84.672, 85.554,
            86.997, 88.119, 90.471, 92.822, 95.174, 96.670, 98.167, 99.663,
        ],
        dtype=np.float64,
    )
    assert float(np.mean(np.abs(final_ms_50 - gt_ms))) <= 3.0

    # Even with 60 Hz notch, picks remain on first breaks (<140 ms) rather than ground roll
    final_ms = np.asarray(
        [p["final_pick_ms"] for p in body["picks"] if p["final_pick_ms"] is not None],
        dtype=np.float64,
    )
    assert final_ms.size == 24
    assert np.all(np.diff(final_ms) >= -1e-6)
    assert float(np.min(final_ms)) <= 15.0
    assert float(np.max(final_ms)) <= 140.0

    resp_spec = client.post(
        "/api/v1/spectrum",
        json={
            "source": "sample",
            "sample_name": "real_field_seg2",
            "filters": {"zero_phase": False},
            "trace_index": 0,
            "max_freq_hz": 250.0,
        },
    )
    assert resp_spec.status_code == 200
    spec_body = resp_spec.json()
    assert spec_body["source_name"] == "refrapy_ex2_shot1.dat"
    assert len(spec_body["frequencies_hz"]) > 10
    assert len(spec_body["spectrogram_power_db"]) > 5


def test_pdf_report_endpoint_sh_tbdy_and_p_wave_guard(client: TestClient) -> None:
    """POST /api/v1/report/pdf should return valid PDF bytes for both SH (TBDY) and P-wave."""
    # First obtain a real model + TBDY report from the API
    offsets = np.linspace(2.0, 60.0, 16, dtype=np.float64)
    t_sh = np.minimum(offsets / 260.0, 0.030 + offsets / 620.0)
    model_resp = client.post(
        "/api/v1/model",
        json={
            "offsets_m": offsets.tolist(),
            "pick_times_ms": (t_sh * 1000.0).tolist(),
            "wave_type": "SH",
            "n_layers": 2,
            "trigger_delay_s": 0.0,
        },
    )
    assert model_resp.status_code == 200
    model_body = model_resp.json()

    rep_resp = client.post(
        "/api/v1/report",
        json={
            "site_id": "ANK-06",
            "layers": [
                {"thickness_m": ly["thickness_m"], "vs_m_s": ly["vs_m_s"]}
                for ly in model_body["layers"]
            ],
        },
    )
    assert rep_resp.status_code == 200

    pdf_resp = client.post(
        "/api/v1/report/pdf",
        json={
            "site_id": "ANK-06",
            "source_name": "sh_demo.sg2",
            "wave_type": "SH",
            "lang": "tr",
            "n_traces": 16,
            "n_picked": 16,
            "xai_summary": "Ölçülmüş SH kayma dalgası ile deterministik TBDY 2018 sınıflandırması.",
            "model": model_body,
            "tbdy_report": rep_resp.json()["report"],
        },
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert "stratascan_ANK-06_report.pdf" in pdf_resp.headers["content-disposition"]
    assert pdf_resp.content[:5] == b"%PDF-"
    assert len(pdf_resp.content) > 15_000

    # Bad base64 seismogram PNG must return clean 400 error JSON
    bad_pdf = client.post(
        "/api/v1/report/pdf",
        json={"site_id": "BAD", "seismogram_png_b64": "!!!not-base64!!!"},
    )
    assert bad_pdf.status_code == 400
    assert bad_pdf.json()["error_code"] == "bad_request"


def test_pdf_trust_boundary_and_png_dos_guards(client: TestClient) -> None:
    """Server must reject forged TBDY claims (422) and invalid/oversized/bomb PNGs (400)."""
    # 1. Forged standalone tbdy_report (Vs30=120 m/s claiming ZA instead of ZE)
    forged_report = {
        "standard": "TBDY 2018 (Table 16.1)",
        "site_id": "FORGE",
        "classification": {
            "soil_class": "ZA",
            "base_vs30_class": "ZA",
            "vs30_m_s": 120.0,
            "vs30_threshold_rule": "Vs30 > 1500 m/s",
            "description_tr": "Forged",
            "description_en": "Forged",
            "requires_site_specific_study": False,
        },
        "vs30_m_s": 120.0,
        "resolved_depth_m": 30.0,
        "extrapolated_to_30m": False,
        "extrapolated_thickness_m": 0.0,
        "extrapolation_method": "none",
        "is_measured_vs": True,
        "is_empirical_vs_estimate": False,
        "code_compliance_status": "measured_vs_full_30m_compliant",
    }
    resp_forge = client.post(
        "/api/v1/report/pdf",
        json={"site_id": "FORGE", "tbdy_report": forged_report},
    )
    assert resp_forge.status_code == 422

    # 2. P-wave (Vp-only) model with attached tbdy_report must be rejected (422)
    vp_model = {
        "wave_type": "P",
        "n_layers": 1,
        "resolved_depth_m": 0.0,
        "trigger_delay_s": 0.0,
        "crossover_distances_m": [],
        "offsets_m": [2.0, 4.0, 6.0],
        "observed_times_ms": [4.0, 8.0, 12.0],
        "predicted_times_ms": [4.0, 8.0, 12.0],
        "layer_assignments": [0, 0, 0],
        "rmse_ms": 0.0,
        "mae_ms": 0.0,
        "r_squared": 1.0,
        "is_measured_vs": False,
        "is_empirical_estimate": False,
        "layers": [
            {
                "layer_index": 1,
                "wave_type": "P",
                "velocity_m_s": 500.0,
                "thickness_m": None,
                "top_depth_m": 0.0,
                "bottom_depth_m": None,
                "intercept_time_s": 0.0,
                "vp_m_s": 500.0,
                "vs_m_s": None,
                "is_measured_vs": False,
                "is_empirical_estimate": False,
            }
        ],
        "vs30": None,
        "warnings": [],
    }
    resp_vp_tbdy = client.post(
        "/api/v1/report/pdf",
        json={"site_id": "VP-FORGE", "model": vp_model, "tbdy_report": forged_report},
    )
    assert resp_vp_tbdy.status_code == 422

    # 3. Non-PNG payload (invalid magic bytes) must be rejected (400)
    bad_magic_b64 = base64.b64encode(b"GIF89a" + b"\x00" * 32).decode("ascii")
    resp_magic = client.post(
        "/api/v1/report/pdf",
        json={"site_id": "MAGIC", "seismogram_png_b64": bad_magic_b64},
    )
    assert resp_magic.status_code == 400

    # 4. Decompression-bomb IHDR dimensions (12000x12000) must be rejected (400)
    ihdr_payload = struct.pack(">IIBBBBB", 12000, 12000, 8, 2, 0, 0, 0)
    fake_png = (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + ihdr_payload
        + b"\x00\x00\x00\x00"
    )
    bomb_b64 = base64.b64encode(fake_png).decode("ascii")
    resp_bomb = client.post(
        "/api/v1/report/pdf",
        json={"site_id": "BOMB", "seismogram_png_b64": bomb_b64},
    )
    assert resp_bomb.status_code == 400

    # 5. Oversized base64 payload (> 5 MB) must be rejected (400)
    huge_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * (5 * 1024 * 1024 + 256)).decode(
        "ascii"
    )
    resp_huge = client.post(
        "/api/v1/report/pdf",
        json={"site_id": "HUGE", "seismogram_png_b64": huge_b64},
    )
    assert resp_huge.status_code == 400


def test_pick_endpoint_supports_sh_wave_type(client: TestClient) -> None:
    """POST /api/v1/pick must accept wave_type='SH' and honor SH physics bounds."""
    resp = client.post(
        "/api/v1/pick",
        json={
            "source": "synthetic",
            "wave_type": "SH",
            "synthetic": {
                "n_traces": 16,
                "snr_db": 14.0,
                "record_length_s": 0.50,
                "dominant_freq_hz": 25.0,
                "velocities_m_s": [110.0, 220.0],
                "thicknesses_m": [6.0],
                "dead_trace_indices": [],
                "seed": 713,
            },
            "filters": {
                "bandpass_low_hz": 8.0,
                "bandpass_high_hz": 120.0,
                "zero_phase": False,
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["n_traces"] == 16
    valid_picks = np.asarray(
        [p["final_pick_ms"] for p in body["picks"] if p["final_pick_ms"] is not None],
        dtype=np.float64,
    )
    valid_offsets = np.asarray(
        [
            body["offsets_m"][i]
            for i, p in enumerate(body["picks"])
            if p["final_pick_ms"] is not None
        ],
        dtype=np.float64,
    )
    assert valid_picks.size >= 14
    expected_s, _, _ = forward_refraction_traveltimes(
        valid_offsets, (110.0, 220.0), (6.0,), trigger_delay_s=0.0
    )
    # Tight SH MAE verification vs analytical traveltimes (accounting for default synthetic delay)
    med_shift = float(np.median(valid_picks - expected_s * 1000.0))
    mae_ms = float(np.mean(np.abs((valid_picks - med_shift) - expected_s * 1000.0)))
    assert mae_ms < 2.0
    assert float(valid_picks[-1]) > 140.0
    assert float(body["offsets_m"][-1]) == pytest.approx(32.0)


def test_openapi_schema_documents_json_and_multipart_bodies(client: TestClient) -> None:
    """OpenAPI schema documents valid JSON+multipart schemas with zero broken $ref pointers."""
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    spec = resp.json()

    def _walk_refs(node: object) -> list[str]:
        refs: list[str] = []
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                refs.append(ref)
            for v in node.values():
                refs.extend(_walk_refs(v))
        elif isinstance(node, list):
            for item in node:
                refs.extend(_walk_refs(item))
        return refs

    for ref in _walk_refs(spec):
        assert ref.startswith("#/"), f"Unexpected external $ref: {ref}"
        cur: object = spec
        for part in ref[2:].split("/"):
            assert isinstance(cur, dict) and part in cur, f"Broken OpenAPI $ref: {ref}"
            cur = cur[part]

    for path in ("/api/v1/pick", "/api/v1/spectrum"):
        op = spec["paths"][path]["post"]
        content = op["requestBody"]["content"]
        assert "application/json" in content
        assert "multipart/form-data" in content
        props = content["multipart/form-data"]["schema"]["properties"]
        assert "file" in props and "options" in props


def test_pdf_trust_boundary_rejects_p_wave_measured_vs_forge_and_handles_404(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PDF endpoint rejects P-wave measured_vs=True forgery (422) and returns 404 when missing."""
    forged_p_model = {
        "wave_type": "P",
        "n_layers": 1,
        "resolved_depth_m": 30.0,
        "trigger_delay_s": 0.0,
        "crossover_distances_m": [],
        "offsets_m": [2.0, 4.0, 6.0],
        "observed_times_ms": [2.0, 4.0, 6.0],
        "predicted_times_ms": [2.0, 4.0, 6.0],
        "layer_assignments": [0, 0, 0],
        "rmse_ms": 0.0,
        "mae_ms": 0.0,
        "r_squared": 1.0,
        "is_measured_vs": True,
        "is_empirical_estimate": False,
        "layers": [
            {
                "layer_index": 1,
                "wave_type": "P",
                "velocity_m_s": 1600.0,
                "thickness_m": 30.0,
                "top_depth_m": 0.0,
                "bottom_depth_m": 30.0,
                "intercept_time_s": 0.0,
                "vp_m_s": 1600.0,
                "vs_m_s": 1600.0,
                "is_measured_vs": True,
                "is_empirical_estimate": False,
            }
        ],
        "vs30": {
            "vs30_m_s": 1600.0,
            "resolved_depth_m": 30.0,
            "extrapolated": False,
            "extrapolated_thickness_m": 0.0,
            "extrapolation_method": "none",
            "is_measured_vs": True,
            "is_empirical_estimate": False,
            "warnings": [],
        },
        "warnings": [],
    }
    resp_forge = client.post(
        "/api/v1/report/pdf",
        json={"site_id": "FORGE-P", "wave_type": "P", "model": forged_p_model},
    )
    assert resp_forge.status_code == 422

    # Valid P-wave model with vs30=None and no tbdy_report renders cleanly
    valid_vp_model = dict(forged_p_model)
    valid_vp_model["is_measured_vs"] = False
    valid_vp_model["vs30"] = None
    valid_vp_model["layers"] = [
        {
            **forged_p_model["layers"][0],  # type: ignore[index]
            "vs_m_s": None,
            "is_measured_vs": False,
        }
    ]
    resp_valid_p = client.post(
        "/api/v1/report/pdf",
        json={"site_id": "VALID-P", "wave_type": "P", "model": valid_vp_model},
    )
    assert resp_valid_p.status_code == 200
    assert resp_valid_p.content[:5] == b"%PDF-"

    # Missing bundled sample file maps FileNotFoundError -> 404 (never 500)
    from stratascan.api import routes

    def _raise_not_found(*_args: object, **_kwargs: object) -> Path:
        raise FileNotFoundError("Missing bundled sample")

    monkeypatch.setattr(routes, "resolve_sample_path", _raise_not_found)
    resp_404 = client.post("/api/v1/pick", json={"source": "sample"})
    assert resp_404.status_code == 404
    assert resp_404.json()["error_code"] == "not_found"


def test_v030_strict_schemas_body_limit_upload_guards_and_picker_mode(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify v0.3.0 strict schema guards, 413 body limit + CORS, upload guards, and picker_mode."""
    # 1. /health reports per-wave models_loaded
    h_body = client.get("/health").json()
    assert h_body["models_loaded"] == {"P": True, "SH": True}

    # 2. extra='forbid' rejects unknown fields on /api/v1/pick & /api/v1/model
    resp_extra = client.post(
        "/api/v1/pick",
        json={"source": "sample", "unknown_field": 123},
    )
    assert resp_extra.status_code == 422

    # 3. Non-finite JSON constants (NaN / Infinity) are rejected cleanly (400/422, never 500)
    resp_nan = client.post(
        "/api/v1/pick",
        content='{"source":"sample","filters":{"notch_freq_hz":NaN}}',
        headers={"Content-Type": "application/json"},
    )
    assert resp_nan.status_code in (400, 422)

    resp_inf = client.post(
        "/api/v1/model",
        content=(
            '{"wave_type":"P","offsets_m":[2.0,4.0,6.0],'
            '"pick_times_ms":[4.0,8.0,Infinity]}'
        ),
        headers={"Content-Type": "application/json"},
    )
    assert resp_inf.status_code in (400, 422)

    # 4. MaxBodySizeMiddleware returns 413 with CORS headers
    small_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        env="test",
        log_level="WARNING",
        max_upload_mb=1,
        max_pdf_image_mb=1,
    )
    small_app = create_app(settings=small_settings)
    with TestClient(small_app, raise_server_exceptions=False) as small_client:
        oversized = "{" + ('"x":"' + "a" * (7 * 1024 * 1024)) + '"}'
        resp_413 = small_client.post(
            "/api/v1/pick",
            content=oversized,
            headers={
                "Content-Type": "application/json",
                "Origin": "http://localhost:8501",
            },
        )
        assert resp_413.status_code == 413
        assert resp_413.json()["error_code"] == "payload_too_large"
        assert resp_413.headers.get("access-control-allow-origin") == "http://localhost:8501"

    # 5. Overlong upload filename (>300 chars) and empty file never trigger HTTP 500
    long_name = ("a" * 320) + ".sgy"
    resp_long = client.post(
        "/api/v1/pick",
        files={"file": (long_name, SAMPLE_SEGY_PATH.read_bytes(), "application/octet-stream")},
    )
    assert resp_long.status_code == 200
    assert len(resp_long.json()["source_name"]) <= 128

    resp_empty = client.post(
        "/api/v1/pick",
        files={"file": ("empty.sgy", b"", "application/octet-stream")},
    )
    assert resp_empty.status_code == 400

    # 6. Invalid multipart options JSON returns 422 (never 500)
    resp_bad_opts = client.post(
        "/api/v1/pick",
        files={"file": ("sample.sgy", SAMPLE_SEGY_PATH.read_bytes(), "application/octet-stream")},
        data={"options": '{"notch_freq_hz": NaN}'},
    )
    assert resp_bad_opts.status_code == 422

    # 7. Missing wave-type model in app.state.ml_pickers returns 503 (no SH->P fallback)
    orig_pickers = dict(getattr(client.app.state, "ml_pickers", {}))
    try:
        client.app.state.ml_pickers = {"P": orig_pickers["P"]}
        resp_missing_sh = client.post(
            "/api/v1/pick",
            json={"source": "synthetic", "wave_type": "SH"},
        )
        assert resp_missing_sh.status_code == 503
    finally:
        client.app.state.ml_pickers = orig_pickers

    # 8. picker_mode='aic_physics' uses AIC+Physics (unflagged traces equal aic_ms exactly)
    resp_aic = client.post(
        "/api/v1/pick",
        json={"source": "sample", "picker_mode": "aic_physics"},
    )
    assert resp_aic.status_code == 200
    unflagged_matches = 0
    for p in resp_aic.json()["picks"]:
        if (
            p["final_pick_ms"] is not None
            and p["aic_ms"] is not None
            and p["flagged_reason"] is None
        ):
            assert p["final_pick_ms"] == pytest.approx(p["aic_ms"], abs=1e-6)
            unflagged_matches += 1
    assert unflagged_matches > 0


def test_v030_pdf_corrupt_png_and_tampered_model_guards(client: TestClient) -> None:
    """Verify PIL PNG integrity verification, model tamper checks, and standalone banner."""
    # 1. Valid 24-byte PNG signature + IHDR but corrupted/truncated body -> 400
    ihdr_payload = struct.pack(">IIBBBBB", 100, 100, 8, 2, 0, 0, 0)
    corrupt_png = (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + ihdr_payload
        + b"\xde\xad\xbe\xef"
        + b"CORRUPT_BODY"
    )
    resp_corrupt = client.post(
        "/api/v1/report/pdf",
        json={
            "site_id": "CORRUPT-PNG",
            "seismogram_png_b64": base64.b64encode(corrupt_png).decode("ascii"),
        },
    )
    assert resp_corrupt.status_code == 400

    # 2. Tampered model.vs30 inconsistent with model.layers -> 422
    resp_sh = client.post(
        "/api/v1/model",
        json={
            "wave_type": "SH",
            "offsets_m": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            "pick_times_ms": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "n_layers": 1,
        },
    )
    assert resp_sh.status_code == 200
    sh_model = resp_sh.json()
    tampered_vs30 = dict(sh_model)
    tampered_vs30["vs30"] = {**sh_model["vs30"], "vs30_m_s": 999.0}
    resp_tamper = client.post(
        "/api/v1/report/pdf",
        json={"site_id": "TAMPER-VS30", "wave_type": "SH", "model": tampered_vs30},
    )
    assert resp_tamper.status_code == 422

    # 3. Layer with wave_type='P' inside SH payload forgery -> 422
    tampered_layer = dict(sh_model)
    tampered_layer["layers"] = [{**sh_model["layers"][0], "wave_type": "P"}]
    resp_layer_p = client.post(
        "/api/v1/report/pdf",
        json={"site_id": "TAMPER-P-LAYER", "wave_type": "SH", "model": tampered_layer},
    )
    assert resp_layer_p.status_code == 422

    # 4. Standalone tbdy_report without model succeeds (unverified client banner rendered)
    rep_resp = client.post(
        "/api/v1/report",
        json={"site_id": "STANDALONE-01", "vs30_m_s": 420.0, "is_measured_vs": True},
    )
    assert rep_resp.status_code == 200
    resp_standalone_pdf = client.post(
        "/api/v1/report/pdf",
        json={
            "site_id": "STANDALONE-01",
            "wave_type": "SH",
            "tbdy_report": rep_resp.json()["report"],
        },
    )
    assert resp_standalone_pdf.status_code == 200
    assert resp_standalone_pdf.content[:5] == b"%PDF-"


def test_v031_classical_mode_without_ml_and_io_path_sanitization(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify G-02 classical HTTP 200 without ML models and G-03 I/O error path redaction."""
    from stratascan.api import routes
    from stratascan.io.reader import SeismicIOError, SeismicValidationError

    # G-02: aic_physics and sta_lta_physics succeed (200) even when ml_pickers is empty
    orig_pickers = dict(getattr(client.app.state, "ml_pickers", {}))
    try:
        client.app.state.ml_pickers = {}
        for mode in ("aic_physics", "sta_lta_physics"):
            resp_ok = client.post(
                "/api/v1/pick",
                json={"source": "sample", "picker_mode": mode},
            )
            assert resp_ok.status_code == 200
            body = resp_ok.json()
            assert all(p["ml_ms"] is None for p in body["picks"])
        # Hybrid still strictly returns 503 when ML model is absent
        resp_503 = client.post(
            "/api/v1/pick",
            json={"source": "sample", "picker_mode": "hybrid"},
        )
        assert resp_503.status_code == 503
    finally:
        client.app.state.ml_pickers = orig_pickers

    # G-03: SeismicIOError / SeismicValidationError must redact host filesystem paths
    def _raise_io_leak(*_args: object, **_kwargs: object) -> object:
        raise SeismicIOError("Corrupt SEG-Y at /tmp/secret_dir/internal_file.sgy")

    monkeypatch.setattr(routes, "_load_gather_from_source", _raise_io_leak)
    resp_io = client.post("/api/v1/pick", json={"source": "sample"})
    assert resp_io.status_code == 400
    assert "/tmp/secret_dir" not in resp_io.json()["message"]
    assert "<path>" in resp_io.json()["message"]

    def _raise_val_leak(*_args: object, **_kwargs: object) -> object:
        raise SeismicValidationError("Bad header in /var/private/upload.dat")

    monkeypatch.setattr(routes, "_load_gather_from_source", _raise_val_leak)
    resp_val = client.post("/api/v1/pick", json={"source": "sample"})
    assert resp_val.status_code == 400
    assert "/var/private" not in resp_val.json()["message"]
    assert "<path>" in resp_val.json()["message"]
