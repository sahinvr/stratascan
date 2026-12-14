"""Dual-phase sliding-window and multi-scale feature extraction for ML first-break picking.

Extracts scale-invariant waveform features jointly from:
- Causal filtered traces (`zero_phase=False`) — zero pre-arrival ringing
- Zero-phase filtered traces (`zero_phase=True`) — zero group delay

Providing both filtered views plus explicit cross-phase differentials enables tree models
to distinguish filter precursor ringing from true causal first-break onsets.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from stratascan.io.reader import SeismicGather
from stratascan.picking.aic import AICConfig, _resolve_aic_window, compute_aic_curve
from stratascan.picking.sta_lta import STALTAConfig, compute_sta_lta_curve
from stratascan.preprocessing.filters import (
    PreprocessedGather,
    PreprocessingConfig,
    preprocess_gather,
)

FEATURE_NAMES: tuple[str, ...] = (
    # Multi-scale causal STA/LTA (log1p)
    "c_stalta_short",
    "c_stalta_med",
    "c_stalta_long",
    # Multi-scale zero-phase STA/LTA (log1p)
    "zp_stalta_short",
    "zp_stalta_med",
    "zp_stalta_long",
    # Multi-scale Allen derivative energy STA/LTA (log1p)
    "c_allen_short",
    "c_allen_med",
    "zp_allen_short",
    "zp_allen_med",
    # Explicit precursor-ringing vs causal-onset contrasts
    "diff_stalta_short",
    "diff_stalta_med",
    "diff_allen_short",
    # Scale-invariant forward/backward log-RMS jumps
    "c_log_rms_jump_short",
    "c_log_rms_jump_med",
    "c_log_rms_jump_long",
    "zp_log_rms_jump_short",
    "zp_log_rms_jump_med",
    "zp_log_rms_jump_long",
    # Forward RMS relative to trace median RMS (local SNR proxy)
    "c_fwd_rms_rel_short",
    "c_fwd_rms_rel_med",
    "zp_fwd_rms_rel_short",
    "zp_fwd_rms_rel_med",
    # Instantaneous & forward peak contrast vs pre-arrival background
    "c_abs_over_bwd_rms",
    "zp_abs_over_bwd_rms",
    "c_fwd_peak_over_bwd_peak",
    "zp_fwd_peak_over_bwd_peak",
    # Causal first-onset vs running-maximum features (invariant to loud later ground roll)
    "c_prior_runmax_over_bg",
    "zp_prior_runmax_over_bg",
    "c_fwd_over_runmax",
    "zp_fwd_over_runmax",
    # Windowed Maeda AIC prominence features
    "c_aic_prominence",
    "zp_aic_prominence",
    "c_aic_dist_to_min",
    "zp_aic_dist_to_min",
    # Local temporal context (-3 ms / +3 ms shifts of medium STA/LTA)
    "c_stalta_med_lag_3ms",
    "c_stalta_med_lead_3ms",
    "zp_stalta_med_lag_3ms",
    "zp_stalta_med_lead_3ms",
)

N_FEATURES: int = len(FEATURE_NAMES)


def _window_sums(values: NDArray[np.float64], n_win: int, *, forward: bool) -> NDArray[np.float64]:
    """Compute exact causal backward or forward moving averages via cumulative sums."""
    n = values.size
    w = max(n_win, 1)
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(values, out=csum[1:])
    idx = np.arange(n, dtype=np.int64)

    if forward:
        end = np.minimum(n, idx + w)
        length = np.maximum(end - idx, 1)
        return (csum[end] - csum[idx]) / length

    start = np.maximum(0, idx - w)
    length = np.maximum(idx - start, 1)
    out = np.zeros(n, dtype=np.float64)
    out[1:] = (csum[idx[1:]] - csum[start[1:]]) / length[1:]
    out[0] = values[0]
    return out


def _forward_max(values: NDArray[np.float64], n_win: int) -> NDArray[np.float64]:
    """Compute maximum over forward window `[i, min(N, i + n_win))`."""
    w = max(n_win, 1)
    if w == 1:
        return values.copy()
    # Flip, apply causal max filter (trailing window), flip back
    origin = -(w // 2)
    return np.asarray(
        ndimage.maximum_filter1d(values, size=w, origin=origin, mode="nearest"),
        dtype=np.float64,
    )


def _backward_max(values: NDArray[np.float64], n_win: int) -> NDArray[np.float64]:
    """Compute maximum over backward window `[max(0, i - n_win), i)`."""
    w = max(n_win, 1)
    shifted = np.empty_like(values)
    shifted[0] = values[0]
    shifted[1:] = values[:-1]
    if w == 1:
        return shifted
    origin = (w - 1) // 2
    return np.asarray(
        ndimage.maximum_filter1d(shifted, size=w, origin=origin, mode="nearest"),
        dtype=np.float64,
    )


def _shift_curve(curve: NDArray[np.float64], shift_samples: int) -> NDArray[np.float64]:
    """Shift a 1D feature curve in time with edge clamping (`+k` looks forward, `-k` looks back)."""
    n = curve.size
    if n == 0 or shift_samples == 0:
        return curve.copy()
    out = np.empty_like(curve)
    if shift_samples > 0:
        if shift_samples >= n:
            out[:] = curve[-1]
        else:
            out[:-shift_samples] = curve[shift_samples:]
            out[-shift_samples:] = curve[-1]
    else:
        k = -shift_samples
        if k >= n:
            out[:] = curve[0]
        else:
            out[:k] = curve[0]
            out[k:] = curve[:-k]
    return out


def _aic_features(
    trace: NDArray[np.float64],
    sampling_rate_hz: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute bounded per-sample AIC prominence and relative distance-to-minimum features."""
    n = trace.size
    cfg = AICConfig()
    margin = max(int(round(cfg.min_margin_s * sampling_rate_hz)), 4)
    lo, hi = _resolve_aic_window(trace, sampling_rate_hz=sampling_rate_hz, cfg=cfg)
    if hi - lo <= 2 * margin + 4:
        lo, hi = 0, n

    aic_win = compute_aic_curve(trace[lo:hi], min_margin_samples=margin)
    finite = np.isfinite(aic_win)

    prominence = np.zeros(n, dtype=np.float64)
    dist_to_min = np.full(n, -10.0, dtype=np.float64)
    if not np.any(finite):
        return prominence, dist_to_min

    finite_vals = aic_win[finite]
    med_aic = float(np.median(finite_vals))
    min_aic = float(np.min(finite_vals))
    scale = max(float(np.std(finite_vals)), 1.0)

    prom_win = np.zeros_like(aic_win)
    n_finite = max(float(finite_vals.size), 1.0)
    prom_win[finite] = np.clip((med_aic - aic_win[finite]) / n_finite, -5.0, 5.0)
    prominence[lo:hi] = prom_win

    dist_win = np.full_like(aic_win, -10.0)
    dist_win[finite] = np.clip((min_aic - aic_win[finite]) / scale, -10.0, 0.0)
    dist_to_min[lo:hi] = dist_win

    return prominence, dist_to_min


def extract_trace_features(
    trace_causal: NDArray[np.float64],
    trace_zero_phase: NDArray[np.float64],
    sampling_rate_hz: float,
) -> NDArray[np.float32]:
    """Extract `(n_samples, N_FEATURES)` dual-phase sliding-window features for one trace."""
    xc = np.asarray(trace_causal, dtype=np.float64)
    xz = np.asarray(trace_zero_phase, dtype=np.float64)
    if xc.ndim != 1 or xz.ndim != 1 or xc.size != xz.size:
        raise ValueError(
            f"Expected matching 1D traces, got shapes {xc.shape} and {xz.shape}."
        )
    n = xc.size
    if n == 0 or (float(np.ptp(xc)) == 0.0 and float(np.ptp(xz)) == 0.0):
        return np.zeros((n, N_FEATURES), dtype=np.float32)

    fs = float(sampling_rate_hz)

    # Multi-scale STA/LTA on causal & zero-phase traces (early-arrival safe min_lta_s=2.5 ms)
    stalta_cfgs = (
        STALTAConfig(
            sta_window_s=0.004, lta_window_s=0.025, min_lta_s=0.0025, water_level_ratio=0.20
        ),
        STALTAConfig(
            sta_window_s=0.010, lta_window_s=0.045, min_lta_s=0.0025, water_level_ratio=0.25
        ),
        STALTAConfig(
            sta_window_s=0.020, lta_window_s=0.080, min_lta_s=0.0025, water_level_ratio=0.25
        ),
    )
    c_sl_s, c_sl_m, c_sl_l = (
        np.log1p(compute_sta_lta_curve(xc, fs, cfg)) for cfg in stalta_cfgs
    )
    z_sl_s, z_sl_m, z_sl_l = (
        np.log1p(compute_sta_lta_curve(xz, fs, cfg)) for cfg in stalta_cfgs
    )

    allen_cfgs = (
        STALTAConfig(
            sta_window_s=0.006,
            lta_window_s=0.030,
            min_lta_s=0.0025,
            cf_mode="allen",
            water_level_ratio=0.20,
        ),
        STALTAConfig(
            sta_window_s=0.014,
            lta_window_s=0.060,
            min_lta_s=0.0025,
            cf_mode="allen",
            water_level_ratio=0.25,
        ),
    )
    c_al_s, c_al_m = (np.log1p(compute_sta_lta_curve(xc, fs, cfg)) for cfg in allen_cfgs)
    z_al_s, z_al_m = (np.log1p(compute_sta_lta_curve(xz, fs, cfg)) for cfg in allen_cfgs)

    # Explicit precursor-ringing vs causal-onset differential features
    diff_sl_s = z_sl_s - c_sl_s
    diff_sl_m = z_sl_m - c_sl_m
    diff_al_s = z_al_s - c_al_s

    # Windowed forward & backward RMS and energy fractions
    c_sq = xc * xc
    z_sq = xz * xz
    c_abs = np.abs(xc)
    z_abs = np.abs(xz)

    n_5ms = max(int(round(0.005 * fs)), 2)
    n_6ms = max(int(round(0.006 * fs)), 2)
    n_10ms = max(int(round(0.010 * fs)), 3)
    n_12ms = max(int(round(0.012 * fs)), 3)
    n_15ms = max(int(round(0.015 * fs)), 4)
    n_24ms = max(int(round(0.024 * fs)), 5)
    n_25ms = max(int(round(0.025 * fs)), 5)
    n_50ms = max(int(round(0.050 * fs)), 8)
    n_80ms = max(int(round(0.080 * fs)), 10)

    # 5th-percentile (p05) of 10 ms smoothed local energy tracks true pre-arrival noise RMS
    # on both white-noise traces (~0.73*sigma) and long field records with brief quiet prefixes.
    c_env10 = _window_sums(c_sq, n_10ms, forward=True)
    z_env10 = _window_sums(z_sq, n_10ms, forward=True)
    c_p05 = float(np.sqrt(np.percentile(c_env10, 5.0)))
    z_p05 = float(np.sqrt(np.percentile(z_env10, 5.0)))
    c_bg_rms = max(c_p05 if c_p05 > 0.0 else float(np.sqrt(np.median(c_env10))), 1e-9)
    z_bg_rms = max(z_p05 if z_p05 > 0.0 else float(np.sqrt(np.median(z_env10))), 1e-9)
    c_eps = 0.1 * c_bg_rms + 1e-12
    z_eps = 0.1 * z_bg_rms + 1e-12

    c_fwd_5 = np.sqrt(np.maximum(_window_sums(c_sq, n_5ms, forward=True), 0.0))
    c_fwd_12 = np.sqrt(np.maximum(_window_sums(c_sq, n_12ms, forward=True), 0.0))
    c_fwd_24 = np.sqrt(np.maximum(_window_sums(c_sq, n_24ms, forward=True), 0.0))
    c_bwd_25 = np.sqrt(np.maximum(_window_sums(c_sq, n_25ms, forward=False), 0.0))
    c_bwd_50 = np.sqrt(np.maximum(_window_sums(c_sq, n_50ms, forward=False), 0.0))
    c_bwd_80 = np.sqrt(np.maximum(_window_sums(c_sq, n_80ms, forward=False), 0.0))

    z_fwd_5 = np.sqrt(np.maximum(_window_sums(z_sq, n_5ms, forward=True), 0.0))
    z_fwd_12 = np.sqrt(np.maximum(_window_sums(z_sq, n_12ms, forward=True), 0.0))
    z_fwd_24 = np.sqrt(np.maximum(_window_sums(z_sq, n_24ms, forward=True), 0.0))
    z_bwd_25 = np.sqrt(np.maximum(_window_sums(z_sq, n_25ms, forward=False), 0.0))
    z_bwd_50 = np.sqrt(np.maximum(_window_sums(z_sq, n_50ms, forward=False), 0.0))
    z_bwd_80 = np.sqrt(np.maximum(_window_sums(z_sq, n_80ms, forward=False), 0.0))

    c_jump_s = np.log(c_fwd_5 + c_eps) - np.log(c_bwd_25 + c_eps)
    c_jump_m = np.log(c_fwd_12 + c_eps) - np.log(c_bwd_50 + c_eps)
    c_jump_l = np.log(c_fwd_24 + c_eps) - np.log(c_bwd_80 + c_eps)
    z_jump_s = np.log(z_fwd_5 + z_eps) - np.log(z_bwd_25 + z_eps)
    z_jump_m = np.log(z_fwd_12 + z_eps) - np.log(z_bwd_50 + z_eps)
    z_jump_l = np.log(z_fwd_24 + z_eps) - np.log(z_bwd_80 + z_eps)

    c_fwd_6 = np.sqrt(np.maximum(_window_sums(c_sq, n_6ms, forward=True), 0.0))
    c_fwd_15 = np.sqrt(np.maximum(_window_sums(c_sq, n_15ms, forward=True), 0.0))
    z_fwd_6 = np.sqrt(np.maximum(_window_sums(z_sq, n_6ms, forward=True), 0.0))
    z_fwd_15 = np.sqrt(np.maximum(_window_sums(z_sq, n_15ms, forward=True), 0.0))

    c_rel_s = np.log1p(c_fwd_6 / c_bg_rms)
    c_rel_m = np.log1p(c_fwd_15 / c_bg_rms)
    z_rel_s = np.log1p(z_fwd_6 / z_bg_rms)
    z_rel_m = np.log1p(z_fwd_15 / z_bg_rms)

    c_abs_ratio = np.log1p(c_abs / (c_bwd_25 + c_eps))
    z_abs_ratio = np.log1p(z_abs / (z_bwd_25 + z_eps))

    c_pk_ratio = np.log1p(_forward_max(c_abs, n_10ms) / (_backward_max(c_abs, n_25ms) + c_eps))
    z_pk_ratio = np.log1p(_forward_max(z_abs, n_10ms) / (_backward_max(z_abs, n_25ms) + z_eps))

    # Running-maximum backward RMS: near 0 before first arrival, high after first arrival
    # -> distinguishes the FIRST arrival from 10-30x louder later surface waves (ground roll)
    c_bwd_12 = np.sqrt(np.maximum(_window_sums(c_sq, n_12ms, forward=False), 0.0))
    z_bwd_12 = np.sqrt(np.maximum(_window_sums(z_sq, n_12ms, forward=False), 0.0))
    c_runmax = np.maximum.accumulate(c_bwd_12)
    z_runmax = np.maximum.accumulate(z_bwd_12)
    c_prior_runmax = np.log1p(c_runmax / (c_bg_rms + c_eps))
    z_prior_runmax = np.log1p(z_runmax / (z_bg_rms + z_eps))
    c_fwd_over_runmax = np.log1p(c_fwd_12 / (c_runmax + c_eps))
    z_fwd_over_runmax = np.log1p(z_fwd_12 / (z_runmax + z_eps))

    c_aic_prom, c_aic_dist = _aic_features(xc, fs)
    z_aic_prom, z_aic_dist = _aic_features(xz, fs)

    shift_3ms = max(int(round(0.003 * fs)), 1)
    c_sl_m_lag = _shift_curve(c_sl_m, -shift_3ms)
    c_sl_m_lead = _shift_curve(c_sl_m, shift_3ms)
    z_sl_m_lag = _shift_curve(z_sl_m, -shift_3ms)
    z_sl_m_lead = _shift_curve(z_sl_m, shift_3ms)

    matrix = np.column_stack(
        [
            c_sl_s,
            c_sl_m,
            c_sl_l,
            z_sl_s,
            z_sl_m,
            z_sl_l,
            c_al_s,
            c_al_m,
            z_al_s,
            z_al_m,
            diff_sl_s,
            diff_sl_m,
            diff_al_s,
            c_jump_s,
            c_jump_m,
            c_jump_l,
            z_jump_s,
            z_jump_m,
            z_jump_l,
            c_rel_s,
            c_rel_m,
            z_rel_s,
            z_rel_m,
            c_abs_ratio,
            z_abs_ratio,
            c_pk_ratio,
            z_pk_ratio,
            c_prior_runmax,
            z_prior_runmax,
            c_fwd_over_runmax,
            z_fwd_over_runmax,
            c_aic_prom,
            z_aic_prom,
            c_aic_dist,
            z_aic_dist,
            c_sl_m_lag,
            c_sl_m_lead,
            z_sl_m_lag,
            z_sl_m_lead,
        ]
    )
    cleaned = np.nan_to_num(matrix, nan=0.0, posinf=10.0, neginf=-10.0)
    return np.asarray(cleaned, dtype=np.float32)


def preprocess_dual_phase(
    gather: SeismicGather,
    base_config: PreprocessingConfig | None = None,
) -> tuple[PreprocessedGather, PreprocessedGather]:
    """Preprocess a gather into paired `(causal, zero_phase)` views sharing channel QC."""
    cfg = base_config if base_config is not None else PreprocessingConfig()
    causal_cfg = replace(cfg, zero_phase=False)
    zp_cfg = replace(cfg, zero_phase=True)
    return preprocess_gather(gather, causal_cfg), preprocess_gather(gather, zp_cfg)
