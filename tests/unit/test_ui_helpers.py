"""Unit tests for Streamlit UI helpers: i18n, CSV export, HIL delta, gauge, XAI, and API client."""

from __future__ import annotations

import csv
import io

import httpx
import pytest

from stratascan.ui.client import APIConnectionError, APIRequestError, StrataScanAPIClient
from stratascan.ui.components import (
    build_channel_qc_ribbon_html,
    build_command_header_html,
    build_hil_delta_html,
    build_tbdy_badge_html,
    build_tbdy_gauge_html,
    build_xai_picking_summary,
    build_xai_tbdy_summary,
    compute_boundary_proximity,
    compute_hil_delta,
    format_compliance_status,
    picks_to_csv,
)
from stratascan.ui.i18n import TRANSLATIONS, t


def test_i18n_en_tr_key_parity_and_formatting() -> None:
    """EN and TR dictionaries must have 100% identical keys and clean placeholder formatting."""
    en_keys = set(TRANSLATIONS["en"].keys())
    tr_keys = set(TRANSLATIONS["tr"].keys())
    assert en_keys == tr_keys
    assert len(en_keys) >= 40

    assert "23/24" in t("tab_seismogram", "en", picked=23, total=24)
    assert "23/24" in t("tab_seismogram", "tr", picked=23, total=24)
    assert "50 Hz" in t("tab_spectrum", "tr", notch="50 Hz ✓")


def test_picks_to_csv_format_and_columns() -> None:
    """CSV export must emit exact engineering header and serialize live/override/muted rows."""
    sample_resp = {
        "n_traces": 3,
        "picks": [
            {
                "trace_index": 0,
                "offset_m": 2.0,
                "sta_lta_ms": 20.1,
                "aic_ms": 19.8,
                "final_pick_ms": 19.9,
                "confidence_score": 0.91,
                "confidence_level": "high",
                "flagged_reason": None,
                "is_manual_override": False,
                "is_muted": False,
            },
            {
                "trace_index": 1,
                "offset_m": 4.0,
                "sta_lta_ms": 25.0,
                "aic_ms": 24.5,
                "final_pick_ms": 24.0,
                "confidence_score": 1.0,
                "confidence_level": "high",
                "flagged_reason": "manual_hil_override",
                "is_manual_override": True,
                "is_muted": False,
            },
            {
                "trace_index": 2,
                "offset_m": 6.0,
                "sta_lta_ms": None,
                "aic_ms": None,
                "final_pick_ms": None,
                "confidence_score": 0.0,
                "confidence_level": "low",
                "flagged_reason": "manual_muted",
                "is_manual_override": False,
                "is_muted": True,
            },
        ],
    }

    csv_str = picks_to_csv(sample_resp)
    rows = list(csv.reader(io.StringIO(csv_str)))
    assert rows[0] == [
        "channel",
        "offset_m",
        "sta_lta_ms",
        "aic_ms",
        "hybrid_ms",
        "confidence",
        "status",
        "manual_override",
        "muted",
    ]
    assert len(rows) == 4
    assert rows[1][0] == "1" and rows[1][4] == "19.900" and rows[1][7] == "False"
    assert rows[2][0] == "2" and rows[2][6] == "manual_hil_override" and rows[2][7] == "True"
    assert rows[3][0] == "3" and rows[3][4] == "" and rows[3][8] == "True"


@pytest.mark.parametrize(
    ("vs30", "expected_adj", "expected_dist", "band_low", "band_high"),
    [
        (120.0, "ZD", 60.0, 0.0, 20.0),
        (342.0, "ZC", 18.0, 20.0, 40.0),
        (368.0, "ZD", 8.0, 40.0, 60.0),
        (1400.0, "ZA", 100.0, 60.0, 80.0),
        (1800.0, "ZB", 300.0, 80.0, 100.0),
    ],
)
def test_boundary_proximity_gauge_math_and_html(
    vs30: float,
    expected_adj: str,
    expected_dist: float,
    band_low: float,
    band_high: float,
) -> None:
    """Boundary proximity gauge should position needle accurately across all 5 TBDY bands."""
    prox = compute_boundary_proximity(vs30)
    assert prox.adjacent_class == expected_adj
    assert prox.distance_m_s == pytest.approx(expected_dist, abs=1e-6)
    assert band_low <= prox.position_pct <= band_high

    html_tr = build_tbdy_gauge_html(vs30, "ZD", lang="tr")
    html_en = build_tbdy_gauge_html(vs30, "ZF", lang="en")
    assert expected_adj in html_tr
    assert "ZF" in html_en


def test_hil_delta_and_html_components() -> None:
    """HIL delta calculator, command header, QC ribbon, and TBDY badge should render cleanly."""
    delta = compute_hil_delta(
        n_overrides=2,
        n_muted=1,
        baseline_model={"rmse_ms": 1.8, "vs30": {"vs30_m_s": 342.0}},
        current_model={"rmse_ms": 0.9, "vs30": {"vs30_m_s": 365.0}},
        baseline_report={"report": {"classification": {"soil_class": "ZD"}}},
        current_report={"report": {"classification": {"soil_class": "ZC"}}},
    )
    assert delta.has_edits is True
    assert delta.baseline_soil_class == "ZD"
    assert delta.current_soil_class == "ZC"

    delta_html = build_hil_delta_html(delta, lang="tr")
    assert "1.80 → 0.90 ms" in delta_html
    assert "342.0 → 365.0 m/s" in delta_html
    assert "ZD → ZC" in delta_html

    hdr_html = build_command_header_html(
        source_name="sample_refraction_24ch.sgy",
        n_traces=24,
        wave_type="P",
        api_online=True,
        model_loaded=True,
        lang="tr",
    )
    assert "STRATASCAN" in hdr_html
    assert "24 ch" in hdr_html

    ribbon_html = build_channel_qc_ribbon_html(
        [
            {"trace_index": 0, "confidence_level": "high", "final_pick_ms": 20.0},
            {"trace_index": 1, "confidence_level": "medium", "final_pick_ms": 24.0},
            {"trace_index": 2, "confidence_level": "low", "flagged_reason": "low_local_snr"},
            {"trace_index": 3, "confidence_level": "low", "flagged_reason": "dead_channel"},
            {"trace_index": 4, "confidence_level": "high", "is_manual_override": True},
        ],
        selected_trace=1,
        lang="en",
    )
    assert "×" in ribbon_html
    assert "★" in ribbon_html
    assert "outline:2px solid #0f172a" in ribbon_html

    badge_html = build_tbdy_badge_html(
        "ZC",
        420.0,
        description="Very dense sand",
        compliance_status="measured_vs_full_30m_compliant",
        requires_site_study=False,
    )
    assert "TBDY 2018: ZC" in badge_html


def test_deterministic_xai_summaries_en_and_tr() -> None:
    """Deterministic XAI summaries should cite dead/corrected traces and TBDY rules accurately."""
    pick_resp = {
        "n_traces": 24,
        "dead_trace_indices": [11],
        "corrupted_trace_indices": [],
        "muted_trace_indices": [2],
        "picks": [
            {"trace_index": 0, "confidence_level": "high", "final_pick_ms": 20.0},
            {
                "trace_index": 21,
                "confidence_level": "medium",
                "final_pick_ms": 62.0,
                "flagged_reason": "physics_outlier_corrected",
            },
            {
                "trace_index": 4,
                "confidence_level": "high",
                "final_pick_ms": 30.0,
                "is_manual_override": True,
            },
        ],
    }
    en_txt = build_xai_picking_summary(pick_resp, notch_enabled=True, lang="en")
    tr_txt = build_xai_picking_summary(pick_resp, notch_enabled=False, lang="tr")
    assert "[12]" in en_txt  # 1-based dead channel 12
    assert "[22]" in en_txt  # 1-based physics-repaired channel 22
    assert "50 Hz" in en_txt
    assert "[12]" in tr_txt and "[22]" in tr_txt

    rep_dict = {
        "vs30_m_s": 342.0,
        "resolved_depth_m": 15.0,
        "extrapolated_to_30m": True,
        "is_empirical_vs_estimate": True,
        "classification": {"soil_class": "ZD", "zf_triggers": []},
    }
    tbdy_en = build_xai_tbdy_summary(rep_dict, lang="en")
    tbdy_tr = build_xai_tbdy_summary(rep_dict, lang="tr")
    assert "342.0 m/s" in tbdy_en and "extrapolation" in tbdy_en.lower()
    assert "empirical" in tbdy_en.lower()
    assert "342.0 m/s" in tbdy_tr and "ZD" in tbdy_tr


def test_api_client_mock_transport_success_and_error_handling() -> None:
    """StrataScanAPIClient should parse JSON responses and map HTTP/network errors cleanly."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "model_loaded": True})
        if request.url.path == "/api/v1/pick":
            return httpx.Response(
                400,
                json={"error_code": "unsupported_format", "message": "Bad file extension"},
            )
        if request.url.path == "/api/v1/report":
            raise httpx.ConnectError("Connection refused", request=request)
        return httpx.Response(200, json={"ok": True})

    client = StrataScanAPIClient(
        base_url="http://test.local",
        transport=httpx.MockTransport(handler),
    )
    assert client.health()["status"] == "ok"

    with pytest.raises(APIRequestError) as exc_info:
        client.pick({"source": "sample"})
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_code == "unsupported_format"

    with pytest.raises(APIConnectionError, match="Cannot reach StrataScan API"):
        client.report({"vs30_m_s": 400.0})


def test_bounded_lru_cache_eviction_and_recency() -> None:
    """BoundedLRUCache must evict least-recently-used entries cleanly at capacity."""
    from stratascan.ui.components import BoundedLRUCache

    cache: BoundedLRUCache[str, int] = BoundedLRUCache(max_entries=2)
    cache.set("a", 1)
    cache.set("b", 2)
    # Touch 'a' so 'b' becomes least-recently-used
    assert cache.get("a") == 1
    cache.set("c", 3)

    assert len(cache) == 2
    assert "a" in cache
    assert "b" not in cache
    assert "c" in cache
    assert cache.get("c") == 3


def test_v02_ui_localization_and_app_helpers() -> None:
    """Verify localized compliance labels, 60 Hz XAI text, shallow warnings, and start_time_s."""
    assert "Ön Değerlendirme" in format_compliance_status(
        "preliminary_shallow_extrapolation_not_code_compliant", lang="tr"
    )
    assert "Not Code-Compliant" in format_compliance_status(
        "preliminary_shallow_extrapolation_not_code_compliant", lang="en"
    )
    tbdy_badge = build_tbdy_badge_html(
        "ZF",
        200.0,
        description="Liquefiable soil",
        compliance_status="requires_site_specific_study_zf",
        requires_site_study=True,
        lang="tr",
    )
    assert "SAHAYA ÖZEL ANALİZ ZORUNLU" in tbdy_badge

    pick_resp_60 = {
        "n_traces": 2,
        "dead_trace_indices": [],
        "corrupted_trace_indices": [],
        "muted_trace_indices": [],
        "picks": [
            {"trace_index": 0, "confidence_level": "high", "final_pick_ms": 10.0},
            {"trace_index": 1, "confidence_level": "high", "final_pick_ms": 20.0},
        ],
    }
    en_60 = build_xai_picking_summary(
        pick_resp_60, notch_enabled=True, notch_freq_hz=60.0, lang="en"
    )
    assert "60 Hz" in en_60 and "50 Hz" not in en_60

    shallow_rep = {
        "vs30_m_s": 342.0,
        "resolved_depth_m": 15.0,
        "extrapolated_to_30m": True,
        "is_measured_vs": True,
        "is_empirical_vs_estimate": False,
        "code_compliance_status": "preliminary_shallow_extrapolation_not_code_compliant",
        "classification": {"soil_class": "ZD", "zf_triggers": []},
    }
    shallow_en = build_xai_tbdy_summary(shallow_rep, lang="en")
    shallow_tr = build_xai_tbdy_summary(shallow_rep, lang="tr")
    assert "not code-compliant" in shallow_en.lower()
    assert "ön değerlendirmedir" in shallow_tr.lower()

    # Verify UI adapter preserves start_time_s sample indexing cleanly
    from stratascan.ui.app import _adapt_pick_response_for_viz, _preset_payload

    sh_payload, sh_wave, sh_sig = _preset_payload("sh")
    assert sh_wave == "SH" and sh_sig == "preset:sh"
    assert sh_payload["source"] == "synthetic"
    mock_pick_resp = {
        "n_traces": 2,
        "n_samples": 100,
        "sampling_rate_hz": 1000.0,
        "start_time_s": 0.050,
        "offsets_m": [2.0, 4.0],
        "dead_trace_indices": [],
        "corrupted_trace_indices": [],
        "muted_trace_indices": [],
        "raw_traces": [[0.1] * 100, [0.2] * 100],
        "processed_traces": [[0.1] * 100, [0.2] * 100],
        "ml_probabilities": [[0.0] * 100, [0.0] * 100],
        "picks": [
            {
                "trace_index": 0,
                "sta_lta_ms": 60.0,
                "aic_ms": 60.0,
                "ml_ms": 60.0,
                "final_pick_ms": 60.0,
                "confidence_score": 0.9,
                "confidence_level": "high",
            },
            {
                "trace_index": 1,
                "sta_lta_ms": 70.0,
                "aic_ms": 70.0,
                "ml_ms": 70.0,
                "final_pick_ms": 70.0,
                "confidence_score": 0.9,
                "confidence_level": "high",
            },
        ],
    }
    g_out, ens_out = _adapt_pick_response_for_viz(mock_pick_resp, use_raw=False)
    assert g_out.start_time_s == pytest.approx(0.050)
    assert list(ens_out.pick_samples) == [10, 20]


def test_v031_xai_domain_gap_advisory_threshold() -> None:
    """Verify G-06 XAI advisory triggers when median(|ml_ms - aic_ms|) > 4.0 ms (EN & TR)."""
    high_gap_resp = {
        "n_traces": 4,
        "dead_trace_indices": [],
        "corrupted_trace_indices": [],
        "muted_trace_indices": [],
        "picks": [
            {
                "trace_index": i,
                "confidence_level": "medium",
                "ml_ms": 20.0 + i * 5.0,
                "aic_ms": 14.0 + i * 5.0,
                "final_pick_ms": 17.0 + i * 5.0,
            }
            for i in range(4)
        ],
    }
    en_high = build_xai_picking_summary(high_gap_resp, lang="en")
    tr_high = build_xai_picking_summary(high_gap_resp, lang="tr")
    assert "aic_physics" in en_high and "6.0 ms" in en_high
    assert "aic_physics" in tr_high and "6.0 ms" in tr_high

    low_gap_resp = {
        **high_gap_resp,
        "picks": [
            {
                "trace_index": i,
                "confidence_level": "high",
                "ml_ms": 20.0 + i * 5.0,
                "aic_ms": 18.5 + i * 5.0,
                "final_pick_ms": 19.2 + i * 5.0,
            }
            for i in range(4)
        ],
    }
    assert "aic_physics" not in build_xai_picking_summary(low_gap_resp, lang="en")
    assert "aic_physics" not in build_xai_picking_summary(low_gap_resp, lang="tr")
