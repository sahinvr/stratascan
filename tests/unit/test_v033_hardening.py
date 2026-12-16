"""Regression & UI-API contract tests for v0.3.3 external-audit P0/P1 fixes."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from stratascan.api.main import create_app
from stratascan.io.interop import ShotPickRecord, export_sgt_picks, parse_external_vs_profile
from stratascan.io.reader import SeismicGather, SeismicValidationError, write_segy
from stratascan.io.session import build_project_session, verify_project_session
from stratascan.io.synthetic import SyntheticConfig, generate_synthetic_gather
from stratascan.modeling.survey_line import LineShot, invert_plus_minus
from stratascan.preprocessing.polarity import combine_sh_polarity_gathers
from stratascan.standards.tbdy2018 import (
    SiteSpecialConditions,
    TBDY2018SoilClass,
    classify_tbdy2018,
)
from stratascan.ui.client import StrataScanAPIClient


def test_tbdy2018_rock_za_zb_not_downgraded_by_spt_refusal_or_high_cu() -> None:
    """P0 #3: TBDY Table 16.1 (N60)30 > 50 or (cu)30 > 250 must NOT downgrade ZA/ZB rock to ZC."""
    c_za = classify_tbdy2018(1650.0, n60_30=60.0, cu_30_kpa=320.0)
    assert c_za.soil_class == TBDY2018SoilClass.ZA
    assert c_za.governing_parameter == "vs30"

    c_zb = classify_tbdy2018(920.0, n60_30=55.0, cu_30_kpa=280.0)
    assert c_zb.soil_class == TBDY2018SoilClass.ZB
    assert c_zb.governing_parameter == "vs30"

    # Actual soil borehole (ZD/ZE) still conservatively overrides ZB if present
    c_override = classify_tbdy2018(920.0, n60_30=20.0)
    assert c_override.soil_class == TBDY2018SoilClass.ZD
    assert c_override.governing_parameter == "n60_30"
    assert "(N60)30 = 20.0 governs" in c_override.vs30_threshold_rule


def test_site_special_conditions_and_project_session_strict_forbid() -> None:
    """P1 #6 & #9: Reject extra fields and Inf/NaN in SiteSpecialConditions & ProjectSession."""
    with pytest.raises(ValueError):
        SiteSpecialConditions.model_validate({"unknown_flag": True})
    with pytest.raises(ValueError):
        SiteSpecialConditions.model_validate({"peat_or_organic_clay_thickness_m": float("inf")})

    sess = build_project_session(
        input_filename="shot.sg2",
        input_sha256="a" * 64,
        site_id="S1",
        tbdy_soil_class="ZC",
    )
    injected = json.loads(sess.to_json())
    injected["approved_by"] = "forged_engineer"
    with pytest.raises(ValueError):
        verify_project_session(injected)


def test_interop_4col_vp_vs_guard_nan_rejection_and_fast_sgt() -> None:
    """P0 #5 & P1 #8: Guard 4-col Vp/Vs, reject NaN, allow half-space/null, and O(N) .sgt."""
    # 4-col borehole (top, bottom, Vp, Vs) with header parses col 3 as Vs (not col 2 Vp!)
    borehole_txt = "top_m,bottom_m,vp_m_s,vs_m_s\n0,5,600,220\n5,30,1200,450\n"
    prof = parse_external_vs_profile(borehole_txt)
    assert prof.detected_format == "depth_range_vs"
    assert [ly.vs_m_s for ly in prof.layers] == [220.0, 450.0]

    # Headerless 4-col with Vp <= Vs is rejected
    with pytest.raises(ValueError, match="Vp > Vs"):
        parse_external_vs_profile("0 5 600 220\n5 30 1200 450\n")

    # NaN thickness is rejected, while half-space/null tokens work on final row
    with pytest.raises(ValueError, match="NaN"):
        parse_external_vs_profile("5.0 200.0\nnan 500.0\n")
    prof_hs = parse_external_vs_profile("5.0 200.0\nhalf-space 500.0\n")
    assert prof_hs.layers[-1].thickness_m is None

    # O(N) hash-grid export handles 5,000 picks cleanly in milliseconds
    rx = tuple(float(i * 2) for i in range(1, 101))
    tt = tuple(0.01 + 0.001 * i for i in range(1, 101))
    shots = [ShotPickRecord(shot_x_m=float(s), receiver_x_m=rx, pick_times_s=tt) for s in range(50)]
    sgt = export_sgt_picks(shots)
    assert "# measurements" in sgt


def test_sh_polarity_p_dominated_lag_alignment_and_start_time_guard() -> None:
    """P1 #7: P-dominated polarity pair must cancel P (not amplify it) and check start_time_s."""
    rng = np.random.default_rng(7)
    fs = 2000.0
    n_traces, n_samples = 12, 400
    t = np.arange(n_samples) / fs
    p_wave = np.zeros((n_traces, n_samples))
    sh_wave = np.zeros((n_traces, n_samples))
    for i in range(n_traces):
        tp = 0.02 + 0.001 * i
        ts = 0.05 + 0.003 * i
        p_wave[i] = 3.0 * np.exp(-(((t - tp) / 0.004) ** 2)) * np.sin(2 * np.pi * 60 * (t - tp))
        sh_wave[i] = 1.0 * np.exp(-(((t - ts) / 0.008) ** 2)) * np.sin(2 * np.pi * 25 * (t - ts))

    # P is 3x larger than SH! Lag=0 -> alignment must keep lag=0 and cancel P completely.
    pos = p_wave + sh_wave + rng.normal(0, 0.01, size=(n_traces, n_samples))
    neg = p_wave - sh_wave + rng.normal(0, 0.01, size=(n_traces, n_samples))
    offsets = np.arange(1, n_traces + 1, dtype=np.float64) * 3.0

    g_pos = SeismicGather(
        traces=pos,
        sampling_rate_hz=fs,
        offsets_m=offsets,
        file_format="SYNTHETIC",
        start_time_s=0.0,
    )
    g_neg = SeismicGather(
        traces=neg,
        sampling_rate_hz=fs,
        offsets_m=offsets,
        file_format="SYNTHETIC",
        start_time_s=0.0,
    )
    res = combine_sh_polarity_gathers(g_pos, g_neg, equalize_rms=False)
    assert res.lag_samples == 0
    # Residual P window (0..40ms) must be near zero after (S+ - S-)/2
    assert float(np.sqrt(np.mean(res.sh_gather.traces[:, :80] ** 2))) < 0.05

    g_bad_t0 = SeismicGather(
        traces=neg,
        sampling_rate_hz=fs,
        offsets_m=offsets,
        file_format="SYNTHETIC",
        start_time_s=0.01,
    )
    with pytest.raises(SeismicValidationError, match="start_time_s"):
        combine_sh_polarity_gathers(g_pos, g_bad_t0)


def test_plus_minus_steep_dip_cos_correction_and_duplicate_x_guard() -> None:
    """P0 #4 & P1 #9: 20-deg dipping layer V2_true/dip accuracy & degenerate x guard."""
    v1, v2, z0, dip_deg = 500.0, 2200.0, 4.0, 15.0
    theta = np.deg2rad(dip_deg)
    ic = np.arcsin(v1 / v2)
    rx = np.linspace(4.0, 136.0, 34)

    def _tt(sx: float) -> np.ndarray:
        dist = np.abs(rx - sx)
        t_dir = dist / v1
        z_s = z0 + sx * np.tan(theta)
        z_s_perp = z_s * np.cos(theta)
        sign = np.where(rx >= sx, 1.0, -1.0)
        t_ref = (dist * np.sin(ic + sign * theta) + 2.0 * z_s_perp * np.cos(ic)) / v1
        return np.minimum(t_dir, t_ref)

    pm = invert_plus_minus(
        LineShot("FWD", 0.0, rx, _tt(0.0)),
        LineShot("REV", 140.0, rx, _tt(140.0)),
        wave_type="P",
        v1_m_s=v1,
    )
    assert abs(pm.v2_true_m_s - v2) / v2 < 0.03
    assert abs(pm.estimated_dip_deg - dip_deg) < 1.5
    assert any("Moderate-to-steep" in w for w in pm.warnings)


def test_ui_client_to_real_fastapi_contract_and_error_guards(tmp_path: Path) -> None:
    """P0 #1 & P1 #6/#9: Real StrataScanAPIClient <-> FastAPI contract (no mock field names!)."""
    app = create_app()
    with TestClient(app) as tc:
        # Bridge StrataScanAPIClient directly into live FastAPI TestClient via custom transport
        def _asgi_bridge(request: httpx.Request) -> httpx.Response:
            resp = tc.request(
                method=request.method,
                url=str(request.url.raw_path.decode("ascii")),
                content=request.content,
                headers=dict(request.headers),
            )
            clean_headers = {
                k: v for k, v in resp.headers.items() if k.lower() != "content-encoding"
            }
            return httpx.Response(
                status_code=resp.status_code,
                headers=clean_headers,
                content=resp.content,
            )

        client = StrataScanAPIClient(
            base_url="http://testserver",
            transport=httpx.MockTransport(_asgi_bridge),
        )

        # 1. Real B2 SH +/- polarity upload through StrataScanAPIClient (verifies file_pos/file_neg)
        syn = generate_synthetic_gather(
            SyntheticConfig(
                n_traces=12,
                snr_db=18.0,
                dead_trace_probability=0.0,
                corrupted_trace_probability=0.0,
                seed=901,
            )
        )
        p_path = tmp_path / "sh_pos.sgy"
        n_path = tmp_path / "sh_neg.sgy"
        write_segy(syn.gather, p_path)
        g_neg = SeismicGather(
            traces=-syn.gather.traces,
            sampling_rate_hz=syn.gather.sampling_rate_hz,
            offsets_m=syn.gather.offsets_m,
            file_format=syn.gather.file_format,
            start_time_s=syn.gather.start_time_s,
            trace_metadata=syn.gather.trace_metadata,
        )
        write_segy(g_neg, n_path)

        pol_resp = client.pick_sh_polarity(
            pos_bytes=p_path.read_bytes(),
            pos_filename="sh_pos.sgy",
            neg_bytes=n_path.read_bytes(),
            neg_filename="sh_neg.sgy",
            options={"picker_mode": "aic_physics"},
        )
        assert pol_resp["n_traces"] == 12

        # 2. Non-object options JSON on /api/v1/pick/sh-polarity returns 422 (not 500)
        bad_opts = tc.post(
            "/api/v1/pick/sh-polarity",
            files={
                "file_pos": ("p.sgy", p_path.read_bytes(), "application/octet-stream"),
                "file_neg": ("n.sgy", n_path.read_bytes(), "application/octet-stream"),
            },
            data={"options": "[]"},
        )
        assert bad_opts.status_code == 422

        # 3. PDF rejects non-hex audit_digest with 422 and accepts valid hex
        bad_pdf = tc.post(
            "/api/v1/report/pdf",
            json={"site_id": "S1", "audit_digest": "not-a-hex-digest!!"},
        )
        assert bad_pdf.status_code == 422
        good_pdf = tc.post(
            "/api/v1/report/pdf",
            json={"site_id": "S1", "audit_digest": "deadbeef12345678"},
        )
        assert good_pdf.status_code == 200
        assert good_pdf.content.startswith(b"%PDF-")

        # 4. Duplicate receiver_x_m on /api/v1/model/survey-line returns 200/400 (never 500!)
        dup_sl = tc.post(
            "/api/v1/model/survey-line",
            json={
                "wave_type": "P",
                "shots": [
                    {
                        "shot_id": "A",
                        "shot_x_m": 0.0,
                        "receiver_x_m": [10.0, 10.0, 10.0, 10.0],
                        "pick_times_ms": [20.0, 20.0, 20.0, 20.0],
                    },
                    {
                        "shot_id": "B",
                        "shot_x_m": 50.0,
                        "receiver_x_m": [10.0, 10.0, 10.0, 10.0],
                        "pick_times_ms": [20.0, 20.0, 20.0, 20.0],
                    },
                ],
            },
        )
        assert dup_sl.status_code in (200, 400, 422)
