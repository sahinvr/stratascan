"""StrataScan Streamlit Seismic Workstation (Phase 5B).

Decoupled UI communicating strictly with the FastAPI backend via `StrataScanAPIClient`.
Launch:
    uvicorn stratascan.api.main:app --host 127.0.0.1 --port 8000
    streamlit run src/stratascan/ui/app.py
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import time
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import streamlit as st
from numpy.typing import NDArray

from stratascan.io.reader import GatherFormat, SeismicGather, TraceMetadata
from stratascan.io.session import build_project_session, compute_bytes_sha256
from stratascan.modeling.refraction import RefractionModel, VelocityLayer, WaveType
from stratascan.modeling.vs30 import ExtrapolationMethod, Vs30Result
from stratascan.picking.base import PickResult
from stratascan.picking.ensemble import ConfidenceLevel, EnsemblePickResult, PickerMode
from stratascan.picking.ml_picker import MLPickResult
from stratascan.picking.physics_filter import PhysicsFilterResult
from stratascan.preprocessing.filters import ChannelQCReport
from stratascan.ui.client import APIConnectionError, APIRequestError, StrataScanAPIClient
from stratascan.ui.components import (
    BoundedLRUCache,
    build_channel_qc_ribbon_html,
    build_command_header_html,
    build_hil_delta_html,
    build_tbdy_badge_html,
    build_tbdy_gauge_html,
    build_xai_card_html,
    build_xai_picking_summary,
    build_xai_tbdy_summary,
    compute_hil_delta,
    picks_to_csv,
)
from stratascan.ui.i18n import Language, t
from stratascan.viz.seismic_plots import (
    SeismicDisplayConfig,
    SeismicViewMode,
    export_gather_png,
    plot_average_spectrum,
    plot_seismic_gather,
    plot_single_trace_xai,
    plot_tx_and_velocity_model,
)
from stratascan.viz.spectral import AverageSpectrumResult
from stratascan.viz.static_plots import _resolve_x_axis

PresetId = Literal["sample", "real_field", "urban", "sh"]


def _preset_payload(preset_id: PresetId) -> tuple[dict[str, Any], WaveType, str]:
    """Return `(base_pick_payload, default_wave_type, preset_signature)` for 1-click demos."""
    if preset_id == "sample":
        return (
            {"source": "sample", "sample_name": "sample_refraction_24ch"},
            "P",
            "preset:sample",
        )
    if preset_id == "real_field":
        return (
            {"source": "sample", "sample_name": "real_field_seg2"},
            "P",
            "preset:real_field",
        )
    if preset_id == "urban":
        return (
            {
                "source": "synthetic",
                "synthetic": {
                    "n_traces": 24,
                    "near_offset_m": 2.0,
                    "receiver_spacing_m": 2.0,
                    "sampling_rate_hz": 2000.0,
                    "record_length_s": 0.25,
                    "snr_db": 3.0,
                    "wavelet_type": "minimum_phase",
                    "dominant_freq_hz": 60.0,
                    "add_mains_hum": True,
                    "mains_hum_ratio": 0.35,
                    "apply_far_offset_attenuation": True,
                    "dead_trace_indices": [5, 17],
                    "seed": 303,
                },
            },
            "P",
            "preset:urban",
        )
    # SH Shear-Wave preset calibrated near the 360 m/s ZD/ZC threshold (~368 m/s)
    return (
        {
            "source": "synthetic",
            "synthetic": {
                "n_traces": 24,
                "near_offset_m": 2.0,
                "receiver_spacing_m": 2.0,
                "sampling_rate_hz": 2000.0,
                "record_length_s": 0.30,
                "snr_db": 14.0,
                "wavelet_type": "minimum_phase",
                "dominant_freq_hz": 45.0,
                "add_mains_hum": True,
                "mains_hum_ratio": 0.12,
                "apply_far_offset_attenuation": True,
                "velocities_m_s": [180.0, 340.0, 620.0],
                "thicknesses_m": [5.0, 10.0],
                "dead_trace_indices": [11],
                "seed": 404,
            },
        },
        "SH",
        "preset:sh",
    )


def _adapt_pick_response_for_viz(
    pick_resp: dict[str, Any],
    *,
    use_raw: bool = False,
) -> tuple[SeismicGather, EnsemblePickResult]:
    """Reconstruct lightweight `SeismicGather` and `EnsemblePickResult` from API JSON."""
    key = "raw_traces" if use_raw else "processed_traces"
    traces = np.asarray(pick_resp[key], dtype=np.float64)
    n_traces, n_samples = traces.shape
    fs = float(pick_resp["sampling_rate_hz"])
    offsets = np.asarray(
        [float(x) if x is not None else float("nan") for x in pick_resp["offsets_m"]],
        dtype=np.float64,
    )
    dead_set = set(pick_resp.get("dead_trace_indices", []))
    corrupted_set = set(pick_resp.get("corrupted_trace_indices", []))
    muted_set = set(pick_resp.get("muted_trace_indices", []))

    meta = tuple(
        TraceMetadata(
            channel_index=i,
            channel_number=i + 1,
            offset_m=float(offsets[i]) if np.isfinite(offsets[i]) else None,
            is_dead=(i in dead_set),
        )
        for i in range(n_traces)
    )
    raw_fmt = str(pick_resp.get("file_format", "SYNTHETIC"))
    fmt: GatherFormat = (
        cast(GatherFormat, raw_fmt) if raw_fmt in ("SEGY", "SEG2", "SYNTHETIC") else "SYNTHETIC"
    )
    gather = SeismicGather(
        traces=traces,
        sampling_rate_hz=fs,
        offsets_m=offsets,
        file_format=fmt,
        start_time_s=float(pick_resp.get("start_time_s", 0.0)),
        trace_metadata=meta,
        warnings=tuple(pick_resp.get("warnings", [])),
    )

    picks_list = pick_resp["picks"]
    sta_t = np.full(n_traces, np.nan, dtype=np.float64)
    aic_t = np.full(n_traces, np.nan, dtype=np.float64)
    ml_t = np.full(n_traces, np.nan, dtype=np.float64)
    fin_t = np.full(n_traces, np.nan, dtype=np.float64)
    fin_s = np.full(n_traces, -1, dtype=np.int64)
    confs = np.zeros(n_traces, dtype=np.float64)
    snrs = np.full(n_traces, np.nan, dtype=np.float64)
    resids = np.full(n_traces, np.nan, dtype=np.float64)
    levels: list[ConfidenceLevel] = []
    reasons: list[str | None] = []
    valid_mask = np.zeros(n_traces, dtype=np.bool_)

    for p in picks_list:
        idx = int(p["trace_index"])
        if p.get("sta_lta_ms") is not None:
            sta_t[idx] = float(p["sta_lta_ms"]) / 1000.0
        if p.get("aic_ms") is not None:
            aic_t[idx] = float(p["aic_ms"]) / 1000.0
        if p.get("ml_ms") is not None:
            ml_t[idx] = float(p["ml_ms"]) / 1000.0
        if p.get("final_pick_ms") is not None:
            fin_t[idx] = float(p["final_pick_ms"]) / 1000.0
            fin_s[idx] = int(round((fin_t[idx] - gather.start_time_s) * fs))
            valid_mask[idx] = True
        confs[idx] = float(p.get("confidence_score", 0.0))
        if p.get("local_snr_db") is not None:
            snrs[idx] = float(p["local_snr_db"])
        if p.get("physics_residual_ms") is not None:
            resids[idx] = float(p["physics_residual_ms"])
        levels.append(cast(ConfidenceLevel, p.get("confidence_level", "low")))
        reasons.append(p.get("flagged_reason"))

    qc_valid = np.array(
        [i not in (dead_set | corrupted_set | muted_set) for i in range(n_traces)],
        dtype=np.bool_,
    )
    qc = ChannelQCReport(
        dead_indices=tuple(sorted(dead_set | muted_set)),
        corrupted_indices=tuple(sorted(corrupted_set)),
        valid_mask=qc_valid,
        trace_rms=np.sqrt(np.mean(traces * traces, axis=1)),
        trace_peak=np.max(np.abs(traces), axis=1),
    )

    def _make_pr(method: str, arr: NDArray[np.float64]) -> PickResult:
        m = np.isfinite(arr)
        samples = np.where(
            m,
            np.rint((np.nan_to_num(arr, nan=0.0) - gather.start_time_s) * fs).astype(np.int64),
            -1,
        )
        return PickResult(
            method=method,
            pick_times_s=arr,
            pick_samples=samples,
            scores=np.where(m, 1.0, 0.0),
            valid_mask=m,
        )

    probs = np.asarray(
        pick_resp.get("ml_probabilities") or np.zeros((n_traces, n_samples)),
        dtype=np.float64,
    )
    phys = PhysicsFilterResult(
        filtered_times_s=fin_t,
        reference_curve_s=fin_t,
        residuals_s=resids / 1000.0,
        outlier_mask=np.zeros(n_traces, dtype=np.bool_),
        monotonicity_violated_mask=np.zeros(n_traces, dtype=np.bool_),
        repaired_mask=np.zeros(n_traces, dtype=np.bool_),
    )
    ens = EnsemblePickResult(
        pick_times_s=fin_t,
        pick_samples=fin_s,
        confidence_scores=confs,
        confidence_levels=tuple(levels),
        flagged_reasons=tuple(reasons),
        local_snr_db=snrs,
        physics_residuals_ms=resids,
        valid_mask=valid_mask,
        qc=qc,
        sta_lta_result=_make_pr("sta_lta", sta_t),
        aic_result=_make_pr("aic", aic_t),
        ml_result=MLPickResult(picks=_make_pr("lightgbm", ml_t), probabilities=probs),
        physics_result=phys,
    )
    return gather, ens


def _adapt_model_response_for_viz(
    model_resp: dict[str, Any],
) -> tuple[RefractionModel, Vs30Result | None]:
    """Reconstruct `RefractionModel` and optional `Vs30Result` from `/api/v1/model` JSON."""
    layers = tuple(
        VelocityLayer(
            layer_index=int(ly["layer_index"]),
            wave_type=cast(WaveType, ly["wave_type"]),
            velocity_m_s=float(ly["velocity_m_s"]),
            thickness_m=float(ly["thickness_m"]) if ly["thickness_m"] is not None else None,
            top_depth_m=float(ly["top_depth_m"]),
            bottom_depth_m=(
                float(ly["bottom_depth_m"]) if ly["bottom_depth_m"] is not None else None
            ),
            intercept_time_s=float(ly["intercept_time_s"]),
            vp_m_s=float(ly["vp_m_s"]) if ly["vp_m_s"] is not None else None,
            vs_m_s=float(ly["vs_m_s"]) if ly["vs_m_s"] is not None else None,
            is_measured_vs=bool(ly["is_measured_vs"]),
            is_empirical_estimate=bool(ly["is_empirical_estimate"]),
        )
        for ly in model_resp["layers"]
    )
    offsets = np.asarray(model_resp["offsets_m"], dtype=np.float64)
    obs_s = np.asarray(model_resp["observed_times_ms"], dtype=np.float64) / 1000.0
    pred_s = np.asarray(model_resp["predicted_times_ms"], dtype=np.float64) / 1000.0
    assign = np.asarray(model_resp["layer_assignments"], dtype=np.int64)

    ref_model = RefractionModel(
        wave_type=cast(WaveType, model_resp["wave_type"]),
        layers=layers,
        crossover_distances_m=tuple(float(x) for x in model_resp["crossover_distances_m"]),
        trigger_delay_s=float(model_resp["trigger_delay_s"]),
        offsets_m=offsets,
        observed_times_s=obs_s,
        predicted_times_s=pred_s,
        layer_assignments=assign,
        time_term_delays_s=np.zeros_like(offsets),
        rmse_ms=float(model_resp["rmse_ms"]),
        mae_ms=float(model_resp["mae_ms"]),
        r_squared=float(model_resp["r_squared"]),
        bic=0.0,
        is_measured_vs=bool(model_resp["is_measured_vs"]),
        is_empirical_estimate=bool(model_resp["is_empirical_estimate"]),
        warnings=tuple(model_resp.get("warnings", [])),
    )

    vs_raw = model_resp.get("vs30")
    vs30_res: Vs30Result | None = None
    if vs_raw is not None:
        vs30_val = float(vs_raw["vs30_m_s"])
        vs30_res = Vs30Result(
            vs30_m_s=vs30_val,
            target_depth_m=30.0,
            resolved_depth_m=float(vs_raw["resolved_depth_m"]),
            total_travel_time_s=30.0 / vs30_val,
            extrapolated=bool(vs_raw["extrapolated"]),
            extrapolated_thickness_m=float(vs_raw["extrapolated_thickness_m"]),
            extrapolation_method=cast(ExtrapolationMethod, vs_raw["extrapolation_method"]),
            contributions=(),
            is_measured_vs=bool(vs_raw["is_measured_vs"]),
            is_empirical_estimate=bool(vs_raw["is_empirical_estimate"]),
            warnings=tuple(vs_raw.get("warnings", [])),
        )
    return ref_model, vs30_res


def _adapt_spectrum_response(spec_resp: dict[str, Any]) -> AverageSpectrumResult:
    """Reconstruct `AverageSpectrumResult` from `/api/v1/spectrum` JSON."""
    freqs = np.asarray(spec_resp["frequencies_hz"], dtype=np.float64)
    raw_db = np.asarray(spec_resp["raw_power_db"], dtype=np.float64)
    proc_db = np.asarray(spec_resp["processed_power_db"], dtype=np.float64)
    return AverageSpectrumResult(
        frequencies_hz=freqs,
        raw_amplitude=10.0 ** (raw_db / 20.0),
        processed_amplitude=10.0 ** (proc_db / 20.0),
        raw_power_db=raw_db,
        processed_power_db=proc_db,
        dominant_freq_raw_hz=float(spec_resp["dominant_freq_raw_hz"]),
        dominant_freq_processed_hz=float(spec_resp["dominant_freq_processed_hz"]),
        n_traces_used=int(spec_resp["n_traces_used"]),
    )


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "lang": "en",
        "active_preset": "sample",
        "source_mode": "preset",
        "active_source_key": "",
        "selected_trace": 0,
        "manual_overrides_ms": {},
        "muted_traces": [],
        "pick_cache": BoundedLRUCache[str, dict[str, Any]](max_entries=8),
        "spectrum_cache": BoundedLRUCache[str, dict[str, Any]](max_entries=12),
        "model_report_cache": BoundedLRUCache[
            str, tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]
        ](max_entries=12),
        "png_cache": BoundedLRUCache[str, bytes](max_entries=8),
        "pdf_cache": BoundedLRUCache[str, bytes](max_entries=8),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _clear_hil_widget_keys() -> None:
    """Clear per-trace HIL widget keys so checkboxes/inputs reset cleanly on Reset or switch."""
    for key in [k for k in st.session_state if str(k).startswith(("hil_mute_", "hil_num_"))]:
        del st.session_state[key]


def _clear_condition_and_empirical_keys() -> None:
    """Reset dataset-scoped TBDY special condition & empirical keys on dataset switch."""
    cond_keys = [
        "allow_empirical_vs",
        "empirical_vp_vs_ratio",
        "cond_liq",
        "cond_col",
        "cond_peat",
        "cond_pi50",
        "cond_soft35",
        "cond_soft35_cu",
        "cond_ze_thick",
        "cond_ze_pi",
        "cond_ze_w",
        "cond_ze_cu",
        "cond_n60_30",
        "cond_cu_30",
    ]
    for key in cond_keys:
        st.session_state.pop(key, None)


def _handle_plotly_selection(
    event: Any,
    trace_x_coords: list[float],
) -> None:
    """Sync `selected_trace` when user clicks a pick marker on the seismogram."""
    if event is None:
        return
    selection = getattr(event, "selection", None)
    if not selection:
        return
    points = selection.get("points", []) if isinstance(selection, dict) else []
    if not points:
        return
    pt = points[0]
    cd = pt.get("customdata")
    if cd is not None:
        try:
            idx = int(cd[0] if isinstance(cd, (list, tuple)) else cd)
            if 0 <= idx < len(trace_x_coords):
                if st.session_state["selected_trace"] != idx:
                    st.session_state["selected_trace"] = idx
                    st.rerun()
                return
        except (TypeError, ValueError):
            pass

    pt_x = pt.get("x")
    if pt_x is None or not trace_x_coords:
        return
    try:
        target_x = float(pt_x)
    except (TypeError, ValueError):
        return

    nearest_idx = int(np.argmin(np.abs(np.asarray(trace_x_coords, dtype=np.float64) - target_x)))
    if st.session_state["selected_trace"] != nearest_idx:
        st.session_state["selected_trace"] = nearest_idx
        st.rerun()


def _check_api_health_cached(client: StrataScanAPIClient) -> tuple[bool, bool]:
    """Query `/health` with a 15-second TTL in session_state while API is healthy."""
    now = time.monotonic()
    cached_url = st.session_state.get("health_cache_url")
    cached_ts = float(st.session_state.get("health_cache_ts", 0.0))
    cached_val = st.session_state.get("health_cache_val")
    if (
        isinstance(cached_val, tuple)
        and len(cached_val) == 2
        and cached_val[0] is True
        and cached_url == client.base_url
        and (now - cached_ts) < 15.0
    ):
        return bool(cached_val[0]), bool(cached_val[1])

    try:
        health = client.health()
        res = (health.get("status") == "ok", bool(health.get("model_loaded", False)))
    except (APIConnectionError, APIRequestError):
        res = (False, False)
    st.session_state["health_cache_url"] = client.base_url
    st.session_state["health_cache_ts"] = now
    st.session_state["health_cache_val"] = res
    return res


def main() -> None:
    """Render the StrataScan Seismic Workstation."""
    st.set_page_config(
        page_title="StrataScan Seismic Workstation",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_session_state()

    client = StrataScanAPIClient()
    lang: Language = cast(Language, st.session_state["lang"])

    # Check FastAPI health (cached 15s when online) without crashing on offline server
    api_online, model_loaded = _check_api_health_cached(client)

    # --- Sidebar: 4 One-Click Demo Scenarios + Input + Filters + Display ---
    with st.sidebar:
        st.markdown(f"### {t('sidebar_presets', lang)}")
        if st.button(t("preset_sample", lang), use_container_width=True, key="btn_preset_sample"):
            st.session_state["source_mode"] = "preset"
            st.session_state["active_preset"] = "sample"
        if st.button(
            t("preset_real_field", lang), use_container_width=True, key="btn_preset_real_field"
        ):
            st.session_state["source_mode"] = "preset"
            st.session_state["active_preset"] = "real_field"
        if st.button(t("preset_urban", lang), use_container_width=True, key="btn_preset_urban"):
            st.session_state["source_mode"] = "preset"
            st.session_state["active_preset"] = "urban"
        if st.button(t("preset_sh", lang), use_container_width=True, key="btn_preset_sh"):
            st.session_state["source_mode"] = "preset"
            st.session_state["active_preset"] = "sh"

        st.divider()
        st.markdown(f"#### {t('sidebar_source', lang)}")
        mode_labels = {
            "preset": t("source_mode_preset", lang),
            "upload": t("source_mode_upload", lang),
            "custom": t("source_mode_custom", lang),
        }
        mode_keys = list(mode_labels.keys())
        current_mode = st.session_state["source_mode"]
        selected_mode = st.radio(
            t("sidebar_source", lang),
            options=mode_keys,
            format_func=lambda k: mode_labels[k],
            index=mode_keys.index(current_mode) if current_mode in mode_keys else 0,
            label_visibility="collapsed",
        )
        st.session_state["source_mode"] = selected_mode

        upload_bytes: bytes | None = None
        upload_filename: str | None = None
        base_payload: dict[str, Any]
        default_wave: WaveType
        source_signature: str

        if selected_mode == "upload":
            uploaded = st.file_uploader(
                t("upload_label", lang),
                type=["sgy", "segy", "sg2", "seg2", "dat"],
            )
            if uploaded is not None:
                upload_bytes = uploaded.getvalue()
                upload_filename = uploaded.name
                digest = hashlib.sha1(upload_bytes).hexdigest()[:10]
                base_payload = {"source": "sample"}
                default_wave = "P"
                source_signature = f"upload:{upload_filename}:{digest}"
            else:
                base_payload, default_wave, source_signature = _preset_payload("sample")
        elif selected_mode == "custom":
            snr_val = st.slider(t("custom_snr", lang), 2.0, 25.0, 12.0, 0.5)
            wavelet_val = st.selectbox(t("custom_wavelet", lang), ["minimum_phase", "ricker"])
            seed_val = int(st.number_input(t("custom_seed", lang), min_value=1, value=2026, step=1))
            base_payload = {
                "source": "synthetic",
                "synthetic": {
                    "n_traces": 24,
                    "snr_db": float(snr_val),
                    "wavelet_type": wavelet_val,
                    "add_mains_hum": True,
                    "mains_hum_ratio": 0.15,
                    "apply_far_offset_attenuation": True,
                    "seed": seed_val,
                },
            }
            default_wave = "P"
            source_signature = f"custom:{snr_val}:{wavelet_val}:{seed_val}"
        else:
            preset_id = cast(PresetId, st.session_state["active_preset"])
            base_payload, default_wave, source_signature = _preset_payload(preset_id)

        wave_options: list[WaveType] = ["P", "SH"]
        wave_type: WaveType = st.selectbox(
            t("wave_type_label", lang),
            options=wave_options,
            index=wave_options.index(default_wave),
            key=f"wave_type_{source_signature}",
        )

        # Reset HIL edits & dataset-scoped conditions when switching datasets
        if st.session_state["active_source_key"] != source_signature:
            st.session_state["active_source_key"] = source_signature
            st.session_state["manual_overrides_ms"] = {}
            st.session_state["muted_traces"] = []
            st.session_state["selected_trace"] = 0
            _clear_hil_widget_keys()
            _clear_condition_and_empirical_keys()

        picker_mode_map: dict[PickerMode, str] = {
            "hybrid": t("picker_hybrid", lang),
            "aic_physics": t("picker_aic_physics", lang),
            "sta_lta_physics": t("picker_sta_lta_physics", lang),
        }
        picker_mode: PickerMode = st.selectbox(
            t("picker_mode_label", lang),
            options=list(picker_mode_map.keys()),
            format_func=lambda k: picker_mode_map[k],
            index=0,
            key="picker_mode_select",
        )

        st.divider()
        st.markdown(f"#### {t('sidebar_filters', lang)}")
        default_bp = (8.0, 120.0) if wave_type == "SH" else (15.0, 180.0)
        bp_low, bp_high = st.slider(
            t("bandpass_label", lang),
            4.0,
            300.0,
            default_bp,
            2.0,
            key=f"bp_{source_signature}_{wave_type}",
        )
        notch_labels = {
            "off": t("notch_off", lang),
            "50": t("notch_50", lang),
            "60": t("notch_60", lang),
        }
        notch_choice = st.radio(
            t("notch_label", lang),
            options=["off", "50", "60"],
            format_func=lambda k: notch_labels[k],
            index=1,
            horizontal=True,
        )
        notch_freq_val: float | None = (
            50.0 if notch_choice == "50" else (60.0 if notch_choice == "60" else None)
        )
        # v0.3.0 defaults to causal Butterworth filtering across all datasets
        zero_phase_on = st.checkbox(
            t("zero_phase_label", lang),
            value=False,
            key=f"zero_phase_{source_signature}",
        )
        agc_on = st.checkbox(t("agc_label", lang), value=False)

        filters_dict: dict[str, Any] = {
            "detrend_mode": "linear",
            "notch_freq_hz": notch_freq_val,
            "notch_harmonics": [1, 3],
            "notch_method": "harmonic",
            "bandpass_low_hz": float(bp_low),
            "bandpass_high_hz": float(bp_high),
            "bandpass_order": 2,
            "zero_phase": bool(zero_phase_on),
            "normalization": "agc" if agc_on else "peak",
        }

        st.divider()
        st.markdown(f"#### {t('sidebar_display', lang)}")
        view_map: dict[SeismicViewMode, str] = {
            "hybrid": t("view_hybrid", lang),
            "wiggle": t("view_wiggle", lang),
            "density": t("view_density", lang),
        }
        view_mode: SeismicViewMode = st.selectbox(
            t("view_mode_label", lang),
            options=list(view_map.keys()),
            format_func=lambda k: view_map[k],
        )
        gain_val = st.slider(t("gain_label", lang), 0.4, 3.0, 1.0, 0.1)
        clip_val = st.slider(t("clip_label", lang), 95.0, 99.5, 98.0, 0.5)
        col_o1, col_o2, col_o3 = st.columns(3)
        show_sta = col_o1.checkbox(t("overlay_sta", lang), value=True)
        show_aic = col_o2.checkbox(t("overlay_aic", lang), value=True)
        show_hyb = col_o3.checkbox(t("overlay_hybrid", lang), value=True)

    # --- Compact Command Header + EN | TR toggle ---
    hdr_col, lang_col = st.columns([0.86, 0.14])
    with lang_col:
        chosen_lang = st.radio(
            "Language",
            options=["en", "tr"],
            format_func=lambda code: code.upper(),
            index=0 if lang == "en" else 1,
            horizontal=True,
            label_visibility="collapsed",
            key="lang_selector",
        )
        if chosen_lang != st.session_state["lang"]:
            st.session_state["lang"] = chosen_lang
            st.rerun()

    if not api_online:
        with hdr_col:
            st.markdown(
                build_command_header_html(
                    source_name="disconnected",
                    n_traces=0,
                    wave_type=wave_type,
                    api_online=False,
                    model_loaded=False,
                    lang=lang,
                ),
                unsafe_allow_html=True,
            )
        st.error(t("api_offline_help", lang, url=client.base_url))
        st.stop()

    # --- Fetch (or reuse cached) baseline & active /api/v1/pick responses ---
    overrides: dict[int, float] = dict(st.session_state["manual_overrides_ms"])
    muted: list[int] = sorted(set(st.session_state["muted_traces"]))
    has_hil_edits = bool(overrides or muted)

    baseline_key = json.dumps(
        [source_signature, wave_type, picker_mode, filters_dict], sort_keys=True
    )
    active_key = (
        json.dumps(
            [source_signature, wave_type, picker_mode, filters_dict, overrides, muted],
            sort_keys=True,
        )
        if has_hil_edits
        else baseline_key
    )
    pick_cache = cast(BoundedLRUCache[str, dict[str, Any]], st.session_state["pick_cache"])

    try:
        baseline_cached = pick_cache.get(baseline_key)
        if baseline_cached is None:
            base_req = {
                **base_payload,
                "wave_type": wave_type,
                "picker_mode": picker_mode,
                "filters": filters_dict,
                "manual_overrides_ms": {},
                "muted_traces": [],
                "include_waveforms": True,
            }
            baseline_cached = client.pick(
                base_req,
                upload_bytes=upload_bytes,
                upload_filename=upload_filename,
            )
            pick_cache.set(baseline_key, baseline_cached)
        baseline_pick: dict[str, Any] = baseline_cached

        if not has_hil_edits:
            active_pick: dict[str, Any] = baseline_pick
        else:
            active_cached = pick_cache.get(active_key)
            if active_cached is None:
                act_req = {
                    **base_payload,
                    "wave_type": wave_type,
                    "picker_mode": picker_mode,
                    "filters": filters_dict,
                    "manual_overrides_ms": {str(k): v for k, v in overrides.items()},
                    "muted_traces": muted,
                    "include_waveforms": True,
                }
                active_cached = client.pick(
                    act_req,
                    upload_bytes=upload_bytes,
                    upload_filename=upload_filename,
                )
                pick_cache.set(active_key, active_cached)
            active_pick = active_cached
    except (APIConnectionError, APIRequestError) as exc:
        st.error(t("err_api_pick", lang, err=exc))
        st.stop()

    # Render live Command Header now that dataset metadata is known
    with hdr_col:
        st.markdown(
            build_command_header_html(
                source_name=str(active_pick["source_name"]),
                n_traces=int(active_pick["n_traces"]),
                wave_type=wave_type,
                api_online=api_online,
                model_loaded=model_loaded,
                lang=lang,
            ),
            unsafe_allow_html=True,
        )

    n_traces = int(active_pick["n_traces"])
    n_samples = int(active_pick["n_samples"])
    fs = float(active_pick["sampling_rate_hz"])
    start_time_s = float(active_pick.get("start_time_s", 0.0))
    exact_start_ms = start_time_s * 1000.0
    max_record_ms = ((n_samples - 1) / fs) * 1000.0
    exact_end_ms = exact_start_ms + max_record_ms
    start_time_ms = float(round(exact_start_ms, 1))
    end_time_ms = float(round(exact_end_ms, 1))
    hil_min_ms = math.ceil(exact_start_ms * 100.0) / 100.0
    hil_max_ms = max(hil_min_ms, math.floor(exact_end_ms * 100.0) / 100.0)

    with st.sidebar:
        default_t_max = (
            min(start_time_ms + 350.0, end_time_ms) if max_record_ms > 400.0 else end_time_ms
        )
        time_win_ms = st.slider(
            t("time_window_label", lang),
            start_time_ms,
            end_time_ms,
            (start_time_ms, default_t_max),
            5.0,
            key=f"time_win_{source_signature}",
        )

    # Ensure selected_trace is in bounds
    if st.session_state["selected_trace"] >= n_traces:
        st.session_state["selected_trace"] = 0

    # Pre-compute modeling & TBDY state (for dynamic tab badges & HIL Before -> After delta)
    n_layers_choice = st.session_state.get("model_n_layers", "auto")
    default_t0_mode = (
        "fixed_0"
        if (
            st.session_state.get("source_mode") == "upload"
            or st.session_state.get("active_preset") == "real_field"
        )
        else "auto"
    )
    t0_mode = str(st.session_state.get(f"t0_mode_{source_signature}", default_t0_mode))
    trigger_delay_val: float | None = 0.0 if t0_mode == "fixed_0" else None
    allow_emp_vs = bool(st.session_state.get("allow_empirical_vs", False))
    emp_ratio = float(st.session_state.get("empirical_vp_vs_ratio", 2.0))
    soft35_cu_raw = float(st.session_state.get("cond_soft35_cu", 0.0))
    ze_pi_raw = float(st.session_state.get("cond_ze_pi", 0.0))
    ze_w_raw = float(st.session_state.get("cond_ze_w", 0.0))
    ze_cu_raw = float(st.session_state.get("cond_ze_cu", 0.0))
    n60_30_raw = float(st.session_state.get("cond_n60_30", 0.0))
    cu_30_raw = float(st.session_state.get("cond_cu_30", 0.0))
    n60_30_val: float | None = n60_30_raw if n60_30_raw > 0.0 else None
    cu_30_val: float | None = cu_30_raw if cu_30_raw > 0.0 else None
    special_conds: dict[str, Any] = {
        "liquefaction_potential": bool(st.session_state.get("cond_liq", False)),
        "collapsible_or_sensitive_clay": bool(st.session_state.get("cond_col", False)),
        "peat_or_organic_clay_thickness_m": float(st.session_state.get("cond_peat", 0.0)),
        "high_plasticity_clay_thickness_m": float(st.session_state.get("cond_pi50", 0.0)),
        "very_thick_soft_clay_thickness_m": float(st.session_state.get("cond_soft35", 0.0)),
        "very_thick_soft_clay_cu_kpa": soft35_cu_raw if soft35_cu_raw > 0.0 else None,
        "soft_clay_thickness_m": float(st.session_state.get("cond_ze_thick", 0.0)),
        "soft_clay_plasticity_index": ze_pi_raw if ze_pi_raw > 0.0 else None,
        "soft_clay_water_content_pct": ze_w_raw if ze_w_raw > 0.0 else None,
        "soft_clay_undrained_shear_kpa": ze_cu_raw if ze_cu_raw > 0.0 else None,
    }
    site_id_val = str(st.session_state.get("site_id_input", "SITE-01"))

    model_report_cache = cast(
        BoundedLRUCache[str, tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]],
        st.session_state["model_report_cache"],
    )

    def _run_model_and_report(
        pick_cache_id: str,
        pick_data: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
        mr_key = hashlib.sha1(
            json.dumps(
                [
                    pick_cache_id,
                    wave_type,
                    n_layers_choice,
                    trigger_delay_val,
                    allow_emp_vs if wave_type == "P" else False,
                    emp_ratio if (wave_type == "P" and allow_emp_vs) else None,
                    site_id_val,
                    n60_30_val,
                    cu_30_val,
                    special_conds,
                ],
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()[:16]
        cached_mr = model_report_cache.get(mr_key)
        if cached_mr is not None:
            return cached_mr

        offsets_valid: list[float] = []
        picks_ms_list: list[float | None] = []
        valid_flags: list[bool] = []
        for item in pick_data["picks"]:
            off = item.get("offset_m")
            pk = item.get("final_pick_ms")
            ok = (off is not None) and (pk is not None) and not bool(item.get("is_muted", False))
            offsets_valid.append(float(off) if off is not None else float(item["trace_index"] + 1))
            picks_ms_list.append(float(pk) if pk is not None else None)
            valid_flags.append(ok)
        if sum(valid_flags) < 3:
            err_res: tuple[dict[str, Any] | None, dict[str, Any] | None, str | None] = (
                None,
                None,
                t("err_min_picks", lang),
            )
            model_report_cache.set(mr_key, err_res)
            return err_res
        try:
            m_resp = client.model(
                {
                    "offsets_m": offsets_valid,
                    "pick_times_ms": picks_ms_list,
                    "valid_mask": valid_flags,
                    "wave_type": wave_type,
                    "n_layers": n_layers_choice,
                    "trigger_delay_s": trigger_delay_val,
                    "allow_empirical_vs": allow_emp_vs if wave_type == "P" else False,
                    "vp_vs_ratio": emp_ratio if (wave_type == "P" and allow_emp_vs) else None,
                }
            )
        except (APIConnectionError, APIRequestError) as exc:
            return None, None, str(exc)

        rep_resp: dict[str, Any] | None = None
        rep_err: str | None = None
        if m_resp.get("vs30") is not None:
            vs_layers_payload = [
                {
                    "thickness_m": ly["thickness_m"],
                    "vs_m_s": ly["vs_m_s"],
                }
                for ly in m_resp["layers"]
                if ly.get("vs_m_s") is not None
            ]
            try:
                rep_resp = client.report(
                    {
                        "site_id": site_id_val,
                        "layers": vs_layers_payload,
                        "is_measured_vs": bool(m_resp["is_measured_vs"]),
                        "is_empirical_estimate": bool(m_resp["is_empirical_estimate"]),
                        "n60_30": n60_30_val,
                        "cu_30_kpa": cu_30_val,
                        "special_conditions": special_conds,
                    }
                )
            except (APIConnectionError, APIRequestError) as exc:
                rep_resp = None
                rep_err = t("err_api_report", lang, err=exc)
        res_tuple = (m_resp, rep_resp, rep_err)
        model_report_cache.set(mr_key, res_tuple)
        return res_tuple

    baseline_model, baseline_report, base_model_err = _run_model_and_report(
        baseline_key, baseline_pick
    )
    if not has_hil_edits:
        current_model, current_report, model_error = (
            baseline_model,
            baseline_report,
            base_model_err,
        )
    else:
        current_model, current_report, model_error = _run_model_and_report(
            active_key, active_pick
        )

    # Dynamic tab labels embedding live status badges (no extra vertical pipeline chrome)
    picked_cnt = sum(1 for p in active_pick["picks"] if p.get("final_pick_ms") is not None)
    notch_badge = (
        f"{int(notch_freq_val)} Hz ✓"
        if notch_freq_val is not None
        else t("notch_badge_off", lang)
    )
    if current_report is not None:
        tbdy_badge_lbl = str(current_report["report"]["classification"]["soil_class"])
    elif wave_type == "P":
        tbdy_badge_lbl = t("vp_only_badge", lang)
    else:
        tbdy_badge_lbl = "—"

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            t("tab_seismogram", lang, picked=picked_cnt, total=n_traces),
            t("tab_spectrum", lang, notch=notch_badge),
            t("tab_model", lang, status=tbdy_badge_lbl),
            t("tab_export", lang),
            t("tab_advanced", lang),
        ]
    )

    gather_proc, ens_proc = _adapt_pick_response_for_viz(active_pick, use_raw=False)
    gather_raw, _ = _adapt_pick_response_for_viz(active_pick, use_raw=True)
    trace_x_coords = _resolve_x_axis(gather_proc)[0].tolist()
    disp_cfg = SeismicDisplayConfig(
        view_mode=view_mode,
        gain=float(gain_val),
        clip_percentile=float(clip_val),
        time_window_ms=(float(time_win_ms[0]), float(time_win_ms[1])),
        show_sta_lta=show_sta,
        show_aic=show_aic,
        show_hybrid=show_hyb,
        title=f"{active_pick['source_name']} ({view_mode.upper()})",
    )

    # =========================================================================
    # TAB 1: Seismogram & Human-in-the-Loop (HIL)
    # =========================================================================
    with tab1:
        st.markdown(
            build_channel_qc_ribbon_html(
                active_pick["picks"],
                selected_trace=int(st.session_state["selected_trace"]),
                lang=lang,
            ),
            unsafe_allow_html=True,
        )

        hil_delta = compute_hil_delta(
            n_overrides=len(overrides),
            n_muted=len(muted),
            baseline_model=baseline_model,
            current_model=current_model,
            baseline_report=baseline_report,
            current_report=current_report,
        )
        delta_col, reset_col = st.columns([0.82, 0.18])
        delta_col.markdown(build_hil_delta_html(hil_delta, lang=lang), unsafe_allow_html=True)
        if reset_col.button(
            t("reset_changes", lang),
            disabled=not hil_delta.has_edits,
            use_container_width=True,
            key="btn_reset_hil",
        ):
            st.session_state["manual_overrides_ms"] = {}
            st.session_state["muted_traces"] = []
            _clear_hil_widget_keys()
            st.rerun()

        compare_opts = ["processed", "raw", "side"]
        compare_labels = {
            "processed": t("compare_processed", lang),
            "raw": t("compare_raw", lang),
            "side": t("compare_side", lang),
        }
        compare_mode = st.radio(
            t("compare_mode", lang),
            options=compare_opts,
            format_func=lambda k: compare_labels[k],
            index=0,
            horizontal=True,
            key=f"compare_waveform_mode_{lang}",
        )

        if compare_mode == "side":
            c_left, c_right = st.columns(2)
            raw_cfg = SeismicDisplayConfig(
                view_mode=view_mode,
                gain=float(gain_val),
                clip_percentile=float(clip_val),
                time_window_ms=(float(time_win_ms[0]), float(time_win_ms[1])),
                show_sta_lta=False,
                show_aic=False,
                show_hybrid=False,
                title=f"RAW — {active_pick['source_name']}",
            )
            c_left.plotly_chart(
                plot_seismic_gather(gather_raw, display_config=raw_cfg),
                use_container_width=True,
                key="seismogram_raw_side",
            )
            sel_event = c_right.plotly_chart(
                plot_seismic_gather(
                    gather_proc,
                    ensemble_result=ens_proc,
                    display_config=disp_cfg,
                    manual_overrides_ms=overrides,
                ),
                use_container_width=True,
                on_select="rerun",
                selection_mode="points",
                key="seismogram_proc_side",
            )
            _handle_plotly_selection(sel_event, trace_x_coords)
        elif compare_mode == "raw":
            raw_cfg = SeismicDisplayConfig(
                view_mode=view_mode,
                gain=float(gain_val),
                clip_percentile=float(clip_val),
                time_window_ms=(float(time_win_ms[0]), float(time_win_ms[1])),
                show_sta_lta=show_sta,
                show_aic=show_aic,
                show_hybrid=show_hyb,
                title=f"RAW — {active_pick['source_name']}",
            )
            sel_event = st.plotly_chart(
                plot_seismic_gather(
                    gather_raw,
                    ensemble_result=ens_proc,
                    display_config=raw_cfg,
                    manual_overrides_ms=overrides,
                ),
                use_container_width=True,
                on_select="rerun",
                selection_mode="points",
                key="seismogram_raw_full",
            )
            _handle_plotly_selection(sel_event, trace_x_coords)
        else:
            sel_event = st.plotly_chart(
                plot_seismic_gather(
                    gather_proc,
                    ensemble_result=ens_proc,
                    display_config=disp_cfg,
                    manual_overrides_ms=overrides,
                ),
                use_container_width=True,
                on_select="rerun",
                selection_mode="points",
                key="seismogram_proc_full",
            )
            _handle_plotly_selection(sel_event, trace_x_coords)

        # --- Quick Trace Inspector & HIL Correction ---
        st.markdown(f"#### {t('hil_inspector', lang)}")
        flagged_only = st.checkbox(t("flagged_only", lang), value=False, key="chk_flagged_only")
        if flagged_only:
            candidate_indices = [
                int(p["trace_index"])
                for p in active_pick["picks"]
                if p.get("confidence_level") != "high"
                or p.get("flagged_reason") is not None
                or bool(p.get("is_muted", False))
            ]
            if not candidate_indices:
                candidate_indices = list(range(n_traces))
        else:
            candidate_indices = list(range(n_traces))

        sel_idx = int(st.session_state["selected_trace"])
        if sel_idx not in candidate_indices:
            sel_idx = candidate_indices[0]
            st.session_state["selected_trace"] = sel_idx

        nav1, nav2, nav3 = st.columns([0.15, 0.70, 0.15])
        cur_pos = candidate_indices.index(sel_idx)
        if nav1.button(f"◀ {t('prev_trace', lang)}", use_container_width=True):
            st.session_state["selected_trace"] = candidate_indices[
                (cur_pos - 1) % len(candidate_indices)
            ]
            st.rerun()
        chosen_idx = nav2.selectbox(
            t("select_trace", lang),
            options=candidate_indices,
            index=cur_pos,
            format_func=lambda i: (
                f"Ch {i + 1} (offset={active_pick['picks'][i]['offset_m']} m · "
                f"{active_pick['picks'][i]['confidence_level']} · "
                f"{active_pick['picks'][i]['flagged_reason'] or 'ok'})"
            ),
            label_visibility="collapsed",
        )
        if int(chosen_idx) != sel_idx:
            st.session_state["selected_trace"] = int(chosen_idx)
            st.rerun()
        if nav3.button(f"{t('next_trace', lang)} ▶", use_container_width=True):
            st.session_state["selected_trace"] = candidate_indices[
                (cur_pos + 1) % len(candidate_indices)
            ]
            st.rerun()

        cur_item = active_pick["picks"][sel_idx]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(
            t("metric_hybrid_pick", lang),
            f"{cur_item['final_pick_ms']:.2f} ms" if cur_item["final_pick_ms"] is not None else "—",
        )
        m2.metric(
            "STA/LTA",
            f"{cur_item['sta_lta_ms']:.2f} ms" if cur_item["sta_lta_ms"] is not None else "—",
        )
        m3.metric(
            "AIC",
            f"{cur_item['aic_ms']:.2f} ms" if cur_item["aic_ms"] is not None else "—",
        )
        m4.metric(
            t("metric_confidence", lang),
            f"{cur_item['confidence_score']:.2f} ({cur_item['confidence_level']})",
        )
        m5.metric(
            t("metric_local_snr", lang),
            f"{cur_item['local_snr_db']:.1f} dB" if cur_item["local_snr_db"] is not None else "—",
        )

        ed1, ed2, ed3 = st.columns([0.45, 0.30, 0.25])
        default_pick_ms = (
            float(cur_item["final_pick_ms"])
            if cur_item["final_pick_ms"] is not None
            else min(exact_start_ms + 30.0, hil_max_ms)
        )
        rounded_default_ms = float(np.clip(round(default_pick_ms, 2), hil_min_ms, hil_max_ms))
        new_pick_ms = ed1.number_input(
            t("manual_pick_ms", lang),
            min_value=hil_min_ms,
            max_value=hil_max_ms,
            value=rounded_default_ms,
            step=0.5,
            key=f"hil_num_{source_signature}_{sel_idx}",
        )
        was_muted = sel_idx in muted
        mute_checked = ed2.checkbox(
            t("mute_trace", lang),
            value=was_muted,
            key=f"hil_mute_{source_signature}_{sel_idx}",
        )
        if ed3.button(t("apply_recompute", lang), type="primary", use_container_width=True):
            updated_overrides = dict(st.session_state["manual_overrides_ms"])
            updated_muted = set(st.session_state["muted_traces"])
            if mute_checked:
                updated_muted.add(sel_idx)
                updated_overrides.pop(sel_idx, None)
            elif was_muted and abs(float(new_pick_ms) - rounded_default_ms) <= 1e-3:
                # Restoring a muted trace without an explicit time edit returns it to auto picking
                updated_muted.discard(sel_idx)
                updated_overrides.pop(sel_idx, None)
            else:
                updated_muted.discard(sel_idx)
                updated_overrides[sel_idx] = float(np.clip(new_pick_ms, hil_min_ms, hil_max_ms))
            st.session_state["manual_overrides_ms"] = updated_overrides
            st.session_state["muted_traces"] = sorted(updated_muted)
            st.rerun()

    # =========================================================================
    # TAB 2: Spectrum & XAI
    # =========================================================================
    with tab2:
        sel_idx_t2 = int(st.session_state["selected_trace"])
        spec_key = json.dumps([source_signature, wave_type, filters_dict], sort_keys=True)
        spectrum_cache = cast(
            BoundedLRUCache[str, dict[str, Any]], st.session_state["spectrum_cache"]
        )
        try:
            spec_resp = spectrum_cache.get(spec_key)
            if spec_resp is None:
                spec_req = {
                    **base_payload,
                    "wave_type": wave_type,
                    "filters": filters_dict,
                    "trace_index": 0,
                    "max_freq_hz": 250.0,
                }
                spec_resp = client.spectrum(
                    spec_req,
                    upload_bytes=upload_bytes,
                    upload_filename=upload_filename,
                )
                spectrum_cache.set(spec_key, spec_resp)
        except (APIConnectionError, APIRequestError) as exc:
            st.error(t("err_api_spectrum", lang, err=exc))
            spec_resp = None

        xai_summary = build_xai_picking_summary(
            active_pick,
            notch_enabled=notch_freq_val is not None,
            notch_freq_hz=notch_freq_val,
            lang=lang,
        )
        st.markdown(
            build_xai_card_html(t("xai_card_title", lang), xai_summary),
            unsafe_allow_html=True,
        )

        if spec_resp is not None:
            st.markdown(f"#### {t('spectrum_title', lang)}")
            st.plotly_chart(
                plot_average_spectrum(
                    _adapt_spectrum_response(spec_resp),
                    notch_freq_hz=notch_freq_val,
                ),
                use_container_width=True,
                key="fft_avg_plot",
            )

        st.markdown(f"#### {t('xai_trace_title', lang)} — Ch {sel_idx_t2 + 1}")
        t2_item = active_pick["picks"][sel_idx_t2]
        st.plotly_chart(
            plot_single_trace_xai(
                gather_proc.traces[sel_idx_t2],
                sampling_rate_hz=fs,
                trace_index=sel_idx_t2,
                start_time_s=start_time_s,
                trace_raw=gather_raw.traces[sel_idx_t2],
                ml_probabilities=ens_proc.ml_result.probabilities[sel_idx_t2],
                sta_lta_pick_ms=t2_item.get("sta_lta_ms"),
                aic_pick_ms=t2_item.get("aic_ms"),
                final_pick_ms=t2_item.get("final_pick_ms"),
                confidence_level=str(t2_item.get("confidence_level", "low")),
            ),
            use_container_width=True,
            key="xai_4panel_plot",
        )

    # =========================================================================
    # TAB 3: Velocity Model & TBDY 2018
    # =========================================================================
    with tab3:
        cfg_c1, cfg_c2 = st.columns([0.35, 0.65])
        layer_opts: list[Any] = ["auto", 1, 2, 3]
        selected_nl = cfg_c1.selectbox(
            t("model_layers_label", lang),
            options=layer_opts,
            index=layer_opts.index(n_layers_choice),
            key="model_n_layers",
        )
        t0_opts = ["fixed_0", "auto"]
        t0_labels = {"fixed_0": t("trigger_fixed_0", lang), "auto": t("trigger_auto", lang)}
        selected_t0 = cfg_c2.radio(
            t("trigger_delay_label", lang),
            options=t0_opts,
            format_func=lambda k: t0_labels[k],
            index=t0_opts.index(t0_mode),
            horizontal=True,
            key=f"t0_mode_{source_signature}",
        )
        if selected_nl != n_layers_choice or selected_t0 != t0_mode:
            st.rerun()

        if model_error is not None:
            st.warning(model_error)
        elif current_model is not None:
            ref_model, vs30_res = _adapt_model_response_for_viz(current_model)
            st.plotly_chart(
                plot_tx_and_velocity_model(ref_model, vs30_result=vs30_res),
                use_container_width=True,
                key="tx_vel_plot",
            )

            st.markdown(f"#### {t('layer_table_title', lang)}")
            st.dataframe(
                pd.DataFrame(current_model["layers"]),
                use_container_width=True,
                hide_index=True,
            )

            # Geophysical Integrity Guard for P-wave
            if wave_type == "P":
                st.warning(
                    f"**{t('p_wave_guard_title', lang)}**\n\n{t('p_wave_guard_body', lang)}"
                )
                emp_col1, emp_col2 = st.columns([0.60, 0.40])
                emp_col1.checkbox(
                    t("allow_empirical_label", lang),
                    value=allow_emp_vs,
                    key="allow_empirical_vs",
                )
                if st.session_state.get("allow_empirical_vs", False):
                    emp_col2.slider(
                        t("vp_vs_ratio_label", lang),
                        1.5,
                        3.0,
                        emp_ratio,
                        0.05,
                        key="empirical_vp_vs_ratio",
                    )

            if current_report is not None:
                rep_obj = current_report["report"]
                cls_obj = rep_obj["classification"]

                st.markdown(
                    build_tbdy_gauge_html(
                        float(rep_obj["vs30_m_s"]),
                        str(cls_obj["soil_class"]),
                        lang=lang,
                    ),
                    unsafe_allow_html=True,
                )
                desc = (
                    str(cls_obj["description_tr"])
                    if lang == "tr"
                    else str(cls_obj["description_en"])
                )
                st.markdown(
                    build_tbdy_badge_html(
                        str(cls_obj["soil_class"]),
                        float(rep_obj["vs30_m_s"]),
                        description=desc,
                        compliance_status=str(rep_obj["code_compliance_status"]),
                        requires_site_study=bool(cls_obj["requires_site_specific_study"]),
                        lang=lang,
                    ),
                    unsafe_allow_html=True,
                )
                tbdy_xai = build_xai_tbdy_summary(rep_obj, lang=lang)
                st.markdown(
                    build_xai_card_html(t("xai_card_title", lang), tbdy_xai),
                    unsafe_allow_html=True,
                )

                with st.expander(t("special_conditions_title", lang), expanded=False):
                    sc1, sc2 = st.columns(2)
                    sc1.checkbox(t("cond_liquefaction", lang), key="cond_liq")
                    sc1.checkbox(t("cond_collapsible", lang), key="cond_col")
                    sc1.number_input(
                        t("cond_ze_thickness", lang), min_value=0.0, step=0.5, key="cond_ze_thick"
                    )
                    sc1.number_input(
                        t("cond_ze_pi", lang), min_value=0.0, step=1.0, key="cond_ze_pi"
                    )
                    sc1.number_input(
                        t("cond_ze_w", lang), min_value=0.0, step=1.0, key="cond_ze_w"
                    )
                    sc1.number_input(
                        t("cond_ze_cu", lang), min_value=0.0, step=1.0, key="cond_ze_cu"
                    )
                    sc2.number_input(t("cond_peat", lang), min_value=0.0, step=0.5, key="cond_peat")
                    sc2.number_input(t("cond_pi50", lang), min_value=0.0, step=0.5, key="cond_pi50")
                    sc2.number_input(
                        t("cond_soft35", lang), min_value=0.0, step=1.0, key="cond_soft35"
                    )
                    sc2.number_input(
                        t("cond_soft35_cu", lang), min_value=0.0, step=5.0, key="cond_soft35_cu"
                    )
                    sc1.number_input(
                        t("cond_n60_30", lang), min_value=0.0, step=1.0, key="cond_n60_30"
                    )
                    sc2.number_input(
                        t("cond_cu_30", lang), min_value=0.0, step=5.0, key="cond_cu_30"
                    )

    # =========================================================================
    # TAB 4: Report & Export
    # =========================================================================
    with tab4:
        st.markdown(f"#### {t('export_title', lang)}")
        csv_text = picks_to_csv(active_pick)
        png_cache = cast(BoundedLRUCache[str, bytes], st.session_state["png_cache"])
        pdf_cache = cast(BoundedLRUCache[str, bytes], st.session_state["pdf_cache"])

        png_cache_key = hashlib.sha1(
            json.dumps(
                [
                    active_key,
                    disp_cfg.view_mode,
                    disp_cfg.gain,
                    disp_cfg.clip_percentile,
                    disp_cfg.time_window_ms,
                    disp_cfg.show_sta_lta,
                    disp_cfg.show_aic,
                    disp_cfg.show_hybrid,
                ],
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()[:16]

        pdf_cache_key = hashlib.sha1(
            json.dumps(
                [
                    png_cache_key,
                    site_id_val,
                    wave_type,
                    lang,
                    n_layers_choice,
                    trigger_delay_val,
                    allow_emp_vs,
                    emp_ratio,
                    n60_30_val,
                    cu_30_val,
                    special_conds,
                ],
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()[:16]

        png_bytes = png_cache.get(png_cache_key)
        pdf_bytes = pdf_cache.get(pdf_cache_key)
        pdf_err_msg: str | None = None

        site_c1, site_c2 = st.columns([0.42, 0.58])
        site_id_val = site_c1.text_input(
            t("site_id_label", lang), value=site_id_val, key="site_id_input"
        )
        trigger_export = site_c2.button(
            t("generate_exports", lang),
            type="primary",
            key="btn_generate_exports",
        )
        # Build/cache verifiable .stratascan.json audit manifest (B4) so PDF & JSON share SHA-256
        audit_cache: dict[str, Any] = st.session_state.setdefault("audit_session_cache", {})
        if pdf_cache_key not in audit_cache:
            input_sha = compute_bytes_sha256(
                upload_bytes if upload_bytes is not None else source_signature.encode("utf-8")
            )
            audit_cache[pdf_cache_key] = build_project_session(
                input_filename=str(active_pick["source_name"]),
                input_sha256=input_sha,
                site_id=site_id_val,
                wave_type=wave_type,
                picker_mode=picker_mode,
                filters=filters_dict,
                manual_overrides_ms=overrides,
                muted_traces=muted,
                model_summary=(
                    {
                        "n_layers": current_model["n_layers"],
                        "rmse_ms": current_model["rmse_ms"],
                        "resolved_depth_m": current_model["resolved_depth_m"],
                        "vs30_m_s": (
                            current_report["report"]["vs30_m_s"]
                            if current_report is not None
                            else None
                        ),
                        "n60_30": n60_30_val,
                        "cu_30_kpa": cu_30_val,
                    }
                    if current_model is not None
                    else {}
                ),
                tbdy_soil_class=(
                    str(current_report["report"]["classification"]["soil_class"])
                    if current_report is not None
                    else None
                ),
            )
        audit_session = audit_cache[pdf_cache_key]

        if trigger_export:
            if png_bytes is None:
                png_bytes = export_gather_png(
                    gather_proc,
                    ensemble_result=ens_proc,
                    display_config=disp_cfg,
                    dpi=300,
                )
                png_cache.set(png_cache_key, png_bytes)

            if pdf_bytes is None:
                xai_pdf_parts = [
                    build_xai_picking_summary(
                        active_pick,
                        notch_enabled=notch_freq_val is not None,
                        notch_freq_hz=notch_freq_val,
                        lang=lang,
                    )
                ]
                if current_report is not None:
                    xai_pdf_parts.append(
                        build_xai_tbdy_summary(current_report["report"], lang=lang)
                    )
                xai_pdf_text = " ".join(xai_pdf_parts)
                try:
                    pdf_payload: dict[str, Any] = {
                        "site_id": site_id_val,
                        "source_name": str(active_pick["source_name"]),
                        "wave_type": wave_type,
                        "lang": lang,
                        "n_traces": n_traces,
                        "n_picked": picked_cnt,
                        "dead_channels": list(active_pick.get("dead_trace_indices", [])),
                        "muted_channels": muted,
                        "manual_overrides_count": len(overrides),
                        "xai_summary": xai_pdf_text,
                        "model": current_model,
                        "tbdy_report": (
                            current_report["report"] if current_report is not None else None
                        ),
                        "n60_30": n60_30_val,
                        "cu_30_kpa": cu_30_val,
                        "special_conditions": special_conds if current_report is not None else {},
                        "audit_digest": audit_session.audit_sha256,
                        "seismogram_png_b64": base64.b64encode(png_bytes).decode("ascii"),
                    }
                    pdf_bytes = client.report_pdf(pdf_payload)
                    pdf_cache.set(pdf_cache_key, pdf_bytes)
                except (APIConnectionError, APIRequestError) as exc:
                    pdf_bytes = None
                    pdf_err_msg = t("err_api_pdf", lang, err=exc)

        if pdf_err_msg is not None:
            st.error(pdf_err_msg)

        if png_bytes is None:
            st.info(t("exports_lazy_hint", lang))

        dl1, dl2, dl3, dl4, dl5, dl6 = st.columns(6)
        if pdf_bytes is not None:
            dl1.download_button(
                t("dl_pdf", lang),
                data=pdf_bytes,
                file_name=f"stratascan_{site_id_val}_report.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
        else:
            dl1.button(t("dl_pdf", lang), disabled=True, use_container_width=True)

        if current_report is not None:
            json_str = json.dumps(current_report["report"], indent=2)
            md_str = str(current_report["markdown_summary"])
            dl2.download_button(
                t("dl_json", lang),
                data=json_str.encode("utf-8"),
                file_name=f"stratascan_tbdy2018_{site_id_val}.json",
                mime="application/json",
                use_container_width=True,
            )
            dl3.download_button(
                t("dl_md", lang),
                data=md_str.encode("utf-8"),
                file_name=f"stratascan_tbdy2018_{site_id_val}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        else:
            dl2.button(t("dl_json", lang), disabled=True, use_container_width=True)
            dl3.button(t("dl_md", lang), disabled=True, use_container_width=True)

        if png_bytes is not None:
            dl4.download_button(
                t("dl_png", lang),
                data=png_bytes,
                file_name=f"stratascan_seismogram_300dpi_{active_pick['source_name']}.png",
                mime="image/png",
                use_container_width=True,
            )
        else:
            dl4.button(t("dl_png", lang), disabled=True, use_container_width=True)
        dl5.download_button(
            t("dl_csv", lang),
            data=csv_text.encode("utf-8"),
            file_name=f"stratascan_picks_{active_pick['source_name']}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        dl6.download_button(
            t("dl_audit", lang),
            data=audit_session.to_json().encode("utf-8"),
            file_name=f"{site_id_val}.stratascan.json",
            mime="application/json",
            use_container_width=True,
        )

        if current_report is not None:
            st.markdown(f"##### {t('md_preview', lang)}")
            st.markdown(current_report["markdown_summary"])
        else:
            st.info(t("no_report_p_wave", lang))

        st.markdown(f"##### {t('csv_preview', lang)}")
        st.code(csv_text, language="csv")

    # =========================================================================
    # TAB 5: Advanced & Interop (B1 Ecosystem · B2 SH +/- · B3 SurveyLine)
    # =========================================================================
    with tab5:
        with st.expander(t("adv_b1_title", lang), expanded=True):
            b1_c1, b1_c2 = st.columns(2)
            with b1_c1:
                exp_fmt = st.radio(
                    "Export Format", options=["sgt", "seisimager"], horizontal=True, key="b1_fmt"
                )
                if st.button("Generate Export", key="b1_exp_btn"):
                    rx_list = [
                        float(p["offset_m"])
                        if p.get("offset_m") is not None
                        else float(p["trace_index"]) * 4.0
                        for p in active_pick["picks"]
                    ]
                    tt_list = [
                        float(p["final_pick_ms"]) if p.get("final_pick_ms") is not None else None
                        for p in active_pick["picks"]
                    ]
                    try:
                        exp_txt = client.export_picks(
                            {
                                "format": exp_fmt,
                                "shots": [
                                    {
                                        "shot_x_m": 0.0,
                                        "receiver_x_m": rx_list,
                                        "pick_times_ms": tt_list,
                                    }
                                ],
                            }
                        )
                        st.session_state["b1_export_state"] = (active_key, exp_fmt, exp_txt)
                    except (APIConnectionError, APIRequestError) as exc:
                        st.error(str(exc))
                exp_state = st.session_state.get("b1_export_state")
                if exp_state and exp_state[0] == active_key and exp_state[1] == exp_fmt:
                    ext = "sgt" if exp_fmt == "sgt" else "txt"
                    st.download_button(
                        f"Download .{ext}",
                        data=str(exp_state[2]).encode("utf-8"),
                        file_name=f"{site_id_val}_picks.{ext}",
                        mime="text/plain",
                    )
                    st.code(str(exp_state[2])[:1200], language="text")
            with b1_c2:
                default_vs_txt = "thickness_m,vs_m_s\n5.0,220.0\n25.0,450.0\n0.0,900.0"
                vs_txt = st.text_area(
                    "Geopsy / MASW / Borehole Vs(z) Profile",
                    value=default_vs_txt,
                    height=130,
                    key="b1_vs_txt",
                )
                if st.button("Compute Vs30 & TBDY 2018", key="b1_imp_btn"):
                    try:
                        imp_res = client.import_vs_profile(
                            {
                                "site_id": site_id_val,
                                "profile_text": vs_txt,
                                "n60_30": n60_30_val,
                                "cu_30_kpa": cu_30_val,
                                "special_conditions": special_conds,
                            }
                        )
                        st.success(
                            f"Vs30 = {imp_res['report']['vs30_m_s']:.1f} m/s · "
                            f"Class: {imp_res['report']['classification']['soil_class']} "
                            f"({imp_res['detected_format']})"
                        )
                        st.markdown(imp_res["markdown_summary"])
                    except (APIConnectionError, APIRequestError) as exc:
                        st.error(str(exc))

        with st.expander(t("adv_b2_title", lang), expanded=False):
            p_up = st.file_uploader("Forward SH Shot (S+)", type=["sgy", "segy", "sg2", "dat"])
            n_up = st.file_uploader("Reverse SH Shot (S-)", type=["sgy", "segy", "sg2", "dat"])
            if p_up is not None and n_up is not None and st.button("Stack & Pick SH", key="b2_btn"):
                try:
                    pol_res = client.pick_sh_polarity(
                        pos_bytes=p_up.getvalue(),
                        pos_filename=p_up.name,
                        neg_bytes=n_up.getvalue(),
                        neg_filename=n_up.name,
                        options={"picker_mode": picker_mode, "filters": filters_dict},
                    )
                    st.success(f"Stacked {pol_res['n_traces']} traces ({pol_res['source_name']}).")
                    st.dataframe(pd.DataFrame(pol_res["picks"]), use_container_width=True)
                except (APIConnectionError, APIRequestError) as exc:
                    st.error(str(exc))

        with st.expander(t("adv_b3_title", lang), expanded=False):
            sample_line = json.dumps(
                {
                    "wave_type": "P",
                    "reciprocal_tolerance_ms": 2.0,
                    "shots": [
                        {
                            "shot_id": "S_FWD",
                            "shot_x_m": 0.0,
                            "receiver_x_m": [4, 12, 20, 28, 36, 44, 52, 60, 68, 76, 84, 92],
                            "pick_times_ms": [8, 24, 40, 56, 61, 65, 69, 73, 77, 81, 85, 89],
                        },
                        {
                            "shot_id": "S_REV",
                            "shot_x_m": 96.0,
                            "receiver_x_m": [4, 12, 20, 28, 36, 44, 52, 60, 68, 76, 84, 92],
                            "pick_times_ms": [89, 85, 81, 77, 73, 69, 65, 61, 56, 40, 24, 8],
                        },
                    ],
                },
                indent=2,
            )
            line_json = st.text_area("SurveyLine JSON", value=sample_line, height=180, key="b3_in")
            if st.button("Run Reciprocal QC & Plus-Minus", key="b3_btn"):
                try:
                    sl_res = client.survey_line(json.loads(line_json))
                    st.dataframe(
                        pd.DataFrame(sl_res["reciprocal_checks"]), use_container_width=True
                    )
                    pm = sl_res.get("plus_minus")
                    if pm is not None:
                        depths = pm["depth_profile_m"]
                        mean_d = float(np.mean(depths)) if depths else 0.0
                        st.success(
                            f"V1 = {pm['v1_m_s']:.1f} m/s · "
                            f"V2_true = {pm['v2_true_m_s']:.1f} m/s · "
                            f"Dip = {pm['estimated_dip_deg']:.2f}° · "
                            f"Mean Depth = {mean_d:.2f} m"
                        )
                        st.dataframe(
                            pd.DataFrame(
                                {
                                    "x_m": pm["geophone_x_m"],
                                    "depth_m": depths,
                                }
                            ),
                            use_container_width=True,
                        )
                except (ValueError, APIConnectionError, APIRequestError) as exc:
                    st.error(str(exc))


if __name__ == "__main__":
    main()
