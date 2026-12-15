"""Unit & API tests for B3 SurveyLine reciprocal QC and Hagedoorn Plus-Minus dipping inversion."""

from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from stratascan.api.main import create_app
from stratascan.config import Settings
from stratascan.modeling.survey_line import (
    LineShot,
    check_reciprocal_times,
    invert_plus_minus,
)


def _dipping_two_layer_times(
    rx: np.ndarray,
    shot_x: float,
    *,
    v1: float,
    v2: float,
    z0_at_x0: float,
    dip_deg: float,
) -> np.ndarray:
    """Exact analytical 2-layer dipping-interface refraction traveltimes (down-dip / up-dip)."""
    theta = math.radians(dip_deg)
    ic = math.asin(v1 / v2)
    # Perpendicular depth to dipping interface at shot_x
    z_perp_shot = (z0_at_x0 + shot_x * math.tan(theta)) * math.cos(theta)
    out = np.empty_like(rx, dtype=np.float64)
    for k, x in enumerate(rx):
        dx = abs(float(x) - shot_x)
        t_direct = dx / v1
        # Down-dip if receiver is in +x direction (interface deepens), up-dip if in -x direction
        sign = 1.0 if float(x) >= shot_x else -1.0
        t_refract = (
            dx * math.sin(ic + sign * theta) / v1
            + 2.0 * z_perp_shot * math.cos(ic) / v1
        )
        out[k] = min(t_direct, t_refract)
    return out


def test_plus_minus_recovers_true_velocity_and_dip_on_10deg_interface() -> None:
    """Plus-Minus must recover true V2 (<3% error) and dipping depth profile on a 10° interface."""
    v1_true = 400.0
    v2_true = 1600.0
    dip_deg = 10.0
    z0 = 4.0

    rx = np.arange(0.0, 100.0, 4.0, dtype=np.float64)  # 25 geophones: 0..96 m
    shot_a_x = 0.0
    shot_b_x = 96.0
    t_fwd = _dipping_two_layer_times(
        rx, shot_a_x, v1=v1_true, v2=v2_true, z0_at_x0=z0, dip_deg=dip_deg
    )
    t_rev = _dipping_two_layer_times(
        rx, shot_b_x, v1=v1_true, v2=v2_true, z0_at_x0=z0, dip_deg=dip_deg
    )

    s_fwd = LineShot("S1_FWD", shot_a_x, rx, t_fwd)
    s_rev = LineShot("S2_REV", shot_b_x, rx, t_rev)

    # 1. Reciprocal time check must pass with ~0 ms discrepancy
    rec = check_reciprocal_times([s_fwd, s_rev], tolerance_ms=2.0)
    assert len(rec) == 1
    assert rec[0].passed is True
    assert rec[0].diff_ms < 0.05

    # 2. Corrupt reverse shot by +5 ms -> reciprocal QC must fail
    s_rev_bad = LineShot("S2_BAD", shot_b_x, rx, t_rev + 0.005)
    rec_bad = check_reciprocal_times([s_fwd, s_rev_bad], tolerance_ms=2.0)
    assert rec_bad[0].passed is False
    assert rec_bad[0].diff_ms == pytest.approx(5.0, abs=0.1)

    # 3. Plus-Minus recovers true V2 far better than single-shot apparent velocities
    pm = invert_plus_minus(s_fwd, s_rev, wave_type="P")
    rel_err_v2 = abs(pm.v2_true_m_s - v2_true) / v2_true
    assert rel_err_v2 < 0.03, f"Expected <3% V2 error, got {pm.v2_true_m_s:.1f} vs {v2_true}"
    assert pm.v2_apparent_fwd_m_s < v2_true < pm.v2_apparent_rev_m_s
    assert pm.estimated_dip_deg == pytest.approx(dip_deg, abs=1.5)

    true_z = z0 + pm.geophone_x_m * math.tan(math.radians(dip_deg))
    assert float(np.mean(np.abs(pm.depth_profile_m - true_z))) < 0.8


def test_survey_line_api_endpoint() -> None:
    """POST /api/v1/model/survey-line returns reciprocal QC and Plus-Minus dipping profile."""
    rx = np.arange(0.0, 100.0, 4.0, dtype=np.float64)
    t_fwd = _dipping_two_layer_times(rx, 0.0, v1=400.0, v2=1500.0, z0_at_x0=4.0, dip_deg=8.0)
    t_rev = _dipping_two_layer_times(rx, 96.0, v1=400.0, v2=1500.0, z0_at_x0=4.0, dip_deg=8.0)

    app = create_app(settings=Settings(_env_file=None, env="test", log_level="WARNING"))  # type: ignore[call-arg]
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/model/survey-line",
            json={
                "wave_type": "P",
                "shots": [
                    {
                        "shot_id": "FWD",
                        "shot_x_m": 0.0,
                        "receiver_x_m": rx.tolist(),
                        "pick_times_ms": (t_fwd * 1000.0).tolist(),
                    },
                    {
                        "shot_id": "REV",
                        "shot_x_m": 96.0,
                        "receiver_x_m": rx.tolist(),
                        "pick_times_ms": (t_rev * 1000.0).tolist(),
                    },
                ],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["n_shots"] == 2
        assert body["reciprocal_checks"][0]["passed"] is True
        assert body["plus_minus"] is not None
        assert body["plus_minus"]["v2_true_m_s"] == pytest.approx(1500.0, rel=0.04)
