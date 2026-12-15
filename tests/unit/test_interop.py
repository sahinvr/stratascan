"""Unit & API tests for B1 ecosystem bridges (.sgt, SeisImager, Geopsy/MASW Vs(z))."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from stratascan.api.main import create_app
from stratascan.config import Settings
from stratascan.io.interop import (
    ShotPickRecord,
    export_seisimager_picks,
    export_sgt_picks,
    parse_external_vs_profile,
)


def test_export_sgt_picks_roundtrip_and_seisimager() -> None:
    """Exported `.sgt` must deduplicate sensors and parse cleanly with PyGIMLi/Refrapy layout."""
    shots = [
        ShotPickRecord(
            shot_x_m=-2.5,
            receiver_x_m=(0.0, 5.0, 10.0, 15.0),
            pick_times_s=(0.008, 0.022, 0.036, None),
        ),
        ShotPickRecord(
            shot_x_m=17.5,
            receiver_x_m=(0.0, 5.0, 10.0, 15.0),
            pick_times_s=(0.048, 0.035, 0.021, 0.009),
        ),
    ]
    sgt_text = export_sgt_picks(shots)
    lines = [ln.strip() for ln in sgt_text.splitlines() if ln.strip()]
    assert lines[0].startswith("6 #")
    assert lines[1] == "#x y"
    assert any(ln.startswith("7 # measurements") for ln in lines)
    assert "#s g t" in lines

    seis_txt = export_seisimager_picks(-2.5, (0.0, 5.0, 10.0), (0.008, 0.022, 0.036))
    assert "Receiver_X_m\tOffset_m\tPick_Time_ms" in seis_txt
    assert "8.0000" in seis_txt


def test_parse_external_vs_profile_geopsy_2col_and_3col() -> None:
    """Parser must handle Geopsy 4-col (with count header), 2-col thickness/Vs, and 3-col depth."""
    geopsy_txt = """
    # thickness vp vs density
    3
    4.5  420.0  185.0  1800
    10.5 780.0  340.0  1950
    0.0  1450.0 680.0  2150
    """
    p_geo = parse_external_vs_profile(geopsy_txt)
    assert p_geo.detected_format == "geopsy_4col"
    assert len(p_geo.layers) == 3
    assert p_geo.layers[0].thickness_m == pytest.approx(4.5)
    assert p_geo.layers[0].vs_m_s == pytest.approx(185.0)
    assert p_geo.layers[2].thickness_m is None
    assert p_geo.layers[2].vs_m_s == pytest.approx(680.0)

    two_col = "thickness_m,vs_m_s\n6.0,210\n14.0,390\n-,780\n"
    p_2 = parse_external_vs_profile(two_col)
    assert p_2.detected_format == "thickness_vs"
    assert len(p_2.layers) == 3
    assert p_2.layers[2].thickness_m is None

    three_col = "top,bottom,vs\n0,5,190\n5,18,360\n18,inf,820\n"
    p_3 = parse_external_vs_profile(three_col)
    assert p_3.detected_format == "depth_range_vs"
    assert [ly.thickness_m for ly in p_3.layers] == [5.0, 13.0, None]

    with pytest.raises(ValueError, match="empty"):
        parse_external_vs_profile("   ")


def test_interop_api_endpoints_sgt_and_geopsy_tbdy() -> None:
    """API interop routes must export `.sgt`/SeisImager and convert Geopsy Vs(z) to TBDY 2018."""
    app = create_app(settings=Settings(_env_file=None, env="test", log_level="WARNING"))  # type: ignore[call-arg]
    with TestClient(app) as client:
        r_sgt = client.post(
            "/api/v1/interop/export-picks",
            json={
                "format": "sgt",
                "shots": [
                    {
                        "shot_x_m": -2.5,
                        "receiver_x_m": [0.0, 5.0, 10.0],
                        "pick_times_ms": [8.0, 22.0, 36.0],
                    }
                ],
            },
        )
        assert r_sgt.status_code == 200
        assert "#s g t" in r_sgt.text

        r_seis = client.post(
            "/api/v1/interop/export-picks",
            json={
                "format": "seisimager",
                "shots": [
                    {
                        "shot_x_m": -2.5,
                        "receiver_x_m": [0.0, 5.0, 10.0],
                        "pick_times_ms": [8.0, 22.0, 36.0],
                    }
                ],
            },
        )
        assert r_seis.status_code == 200
        assert "Pick_Time_ms" in r_seis.text

        r_vs = client.post(
            "/api/v1/interop/import-vs-profile",
            json={
                "site_id": "GEOPSY-01",
                "profile_text": "5.0 450 220 1800\n25.0 900 450 1950\n0.0 1800 850 2200\n",
            },
        )
        assert r_vs.status_code == 200
        body = r_vs.json()
        assert body["detected_format"] == "geopsy_4col"
        assert body["n_layers"] == 3
        assert body["report"]["classification"]["soil_class"] == "ZC"
        assert body["report"]["code_compliance_status"] == "measured_vs_full_30m_compliant"
