"""Professional Plotly and 300 DPI Matplotlib seismic visualization generators.

Follows geophysical plotting conventions:
- `t = 0` at top of seismograms, time increasing downward (ms).
- Subsurface depth `z = 0` at top, depth increasing downward (m) with 30 m Vs30 marker.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import plotly.graph_objects as go
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from plotly.subplots import make_subplots

from stratascan.io.reader import SeismicGather
from stratascan.modeling.refraction import RefractionModel
from stratascan.modeling.vs30 import Vs30Result
from stratascan.picking.aic import AICConfig, _resolve_aic_window, compute_aic_curve
from stratascan.picking.ensemble import EnsemblePickResult
from stratascan.picking.sta_lta import compute_sta_lta_curve
from stratascan.viz.spectral import AverageSpectrumResult, compute_trace_spectrogram

SeismicViewMode = Literal["wiggle", "density", "hybrid"]

CONFIDENCE_COLORS: dict[str, str] = {
    "high": "#16a34a",
    "medium": "#eab308",
    "low": "#dc2626",
}


@dataclass(frozen=True)
class SeismicDisplayConfig:
    """Display controls for seismic gather visualization."""

    view_mode: SeismicViewMode = "hybrid"
    gain: float = 1.0
    clip_percentile: float = 98.0
    soft_clip: bool = True
    time_window_ms: tuple[float, float] | None = None
    show_sta_lta: bool = True
    show_aic: bool = True
    show_hybrid: bool = True
    title: str = "StrataScan Seismic Shot Gather"

    def __post_init__(self) -> None:
        if self.gain <= 0.0:
            raise ValueError("gain must be strictly positive.")
        if not (50.0 <= self.clip_percentile <= 100.0):
            raise ValueError("clip_percentile must lie in [50.0, 100.0].")
        if self.time_window_ms is not None and self.time_window_ms[0] >= self.time_window_ms[1]:
            raise ValueError("time_window_ms must satisfy start_ms < end_ms.")


def _resolve_x_axis(gather: SeismicGather) -> tuple[NDArray[np.float64], str, float]:
    """Return trace x-coordinates (offsets if valid, else channel numbers) and spacing."""
    if gather.has_valid_offsets:
        x = gather.offsets_m.astype(np.float64)
        label = "Offset (m)"
    else:
        x = np.arange(1, gather.n_traces + 1, dtype=np.float64)
        label = "Channel #"

    if x.size > 1:
        diffs = np.diff(np.sort(x))
        pos_diffs = diffs[diffs > 0.0]
        spacing = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 1.0
    else:
        spacing = 1.0
    return x, label, spacing


def _compute_clip_limit(traces: NDArray[np.float64], clip_percentile: float) -> float:
    """Compute symmetric p98 (or configured percentile) contrast clip limit across live traces."""
    abs_vals = np.abs(traces)
    nonzero = abs_vals[abs_vals > 0.0]
    if nonzero.size == 0:
        return 1.0
    val = float(np.percentile(nonzero, clip_percentile))
    return max(val, 1e-9)


def _apply_display_clip(
    traces: NDArray[np.float64],
    gain: float,
    clip_val: float,
    *,
    soft_clip: bool,
) -> NDArray[np.float64]:
    """Scale traces by `gain` and apply either smooth `tanh` soft-clipping or hard clipping."""
    scaled = traces * gain
    if soft_clip:
        denom = max(clip_val, 1e-12)
        return np.asarray(denom * np.tanh(scaled / denom), dtype=np.float64)
    return np.asarray(np.clip(scaled, -clip_val, clip_val), dtype=np.float64)


def _compute_edges_from_centers(
    centers: NDArray[np.float64],
    default_step: float,
) -> NDArray[np.float64]:
    """Build strictly monotonic pcolormesh cell edges from sorted 1D centers."""
    n = centers.size
    if n == 1:
        half = 0.5 * max(default_step, 1.0)
        return np.array([centers[0] - half, centers[0] + half], dtype=np.float64)
    midpoints = 0.5 * (centers[:-1] + centers[1:])
    first_edge = centers[0] - 0.5 * max(float(centers[1] - centers[0]), 1e-6)
    last_edge = centers[-1] + 0.5 * max(float(centers[-1] - centers[-2]), 1e-6)
    return np.concatenate([[first_edge], midpoints, [last_edge]])


def plot_seismic_gather(
    gather: SeismicGather,
    *,
    ensemble_result: EnsemblePickResult | None = None,
    display_config: SeismicDisplayConfig | None = None,
    manual_overrides_ms: dict[int, float] | None = None,
) -> go.Figure:
    """Build an interactive Plotly seismogram (`t = 0` at top) with algorithm overlays.

    Supports:
    - `"wiggle"`: Wiggle traces with positive-lobe Variable Area (VA) fill
    - `"density"`: 2D Bipolar Seismic Density (`RdBu_r`) with symmetric p98 contrast clipping
    - `"hybrid"`: 2D Bipolar Density background with overlaid crisp wiggle traces
    """
    cfg = display_config if display_config is not None else SeismicDisplayConfig()
    time_ms = gather.time_axis_s * 1000.0
    x_coords, x_label, dx = _resolve_x_axis(gather)

    t_min_ms = float(time_ms[0])
    t_max_ms = float(time_ms[-1])
    if cfg.time_window_ms is not None:
        t_min_ms = max(t_min_ms, cfg.time_window_ms[0])
        t_max_ms = min(t_max_ms, cfg.time_window_ms[1])

    win_mask = (time_ms >= t_min_ms) & (time_ms <= t_max_ms)
    if int(np.sum(win_mask)) < 2:
        win_mask = np.ones_like(time_ms, dtype=np.bool_)

    t_view = time_ms[win_mask]
    traces_view = gather.traces[:, win_mask]
    clip_val = _compute_clip_limit(traces_view, cfg.clip_percentile)
    z_clipped = _apply_display_clip(traces_view, cfg.gain, clip_val, soft_clip=cfg.soft_clip)

    fig = go.Figure()

    # 1. 2D Bipolar Seismic Density layer
    if cfg.view_mode in ("density", "hybrid"):
        fig.add_trace(
            go.Heatmap(
                x=x_coords,
                y=t_view,
                z=z_clipped.T,
                colorscale="RdBu_r",
                zmid=0.0,
                zmin=-clip_val,
                zmax=clip_val,
                opacity=0.82 if cfg.view_mode == "hybrid" else 1.0,
                colorbar=dict(title="Amp (p98)", len=0.65, y=0.5),
                hovertemplate=(
                    f"{x_label}: %{{x:.1f}}<br>Time: %{{y:.1f}} ms"
                    "<br>Amp: %{z:.3f}<extra></extra>"
                ),
                name="Seismic Density",
            )
        )

    # 2. Wiggle + Positive-Lobe Variable Area layer
    if cfg.view_mode in ("wiggle", "hybrid"):
        wiggle_scale = 0.45 * dx * cfg.gain / clip_val
        wiggle_x: list[float | None] = []
        wiggle_y: list[float | None] = []

        for i in range(gather.n_traces):
            x0 = float(x_coords[i])
            tr = traces_view[i]
            disp = np.clip(tr * wiggle_scale, -0.48 * dx, 0.48 * dx)
            xs = x0 + disp

            if cfg.view_mode == "wiggle":
                # Positive-lobe Variable Area fill polygon closed against trace baseline x0
                pos_x = x0 + np.maximum(disp, 0.0)
                poly_x = np.concatenate([[x0], pos_x, [x0]])
                poly_y = np.concatenate([[t_view[0]], t_view, [t_view[-1]]])
                fig.add_trace(
                    go.Scatter(
                        x=poly_x,
                        y=poly_y,
                        fill="toself",
                        fillcolor="rgba(30, 41, 59, 0.72)",
                        line=dict(width=0),
                        mode="lines",
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )

            wiggle_x.extend(xs.tolist())
            wiggle_x.append(None)
            wiggle_y.extend(t_view.tolist())
            wiggle_y.append(None)

        fig.add_trace(
            go.Scatter(
                x=wiggle_x,
                y=wiggle_y,
                mode="lines",
                line=dict(color="#0f172a", width=1.1 if cfg.view_mode == "wiggle" else 0.85),
                name="Wiggle Traces",
                hoverinfo="skip",
            )
        )

    # 3. Algorithm comparison & confidence-coded pick overlays
    if ensemble_result is not None:
        if cfg.show_sta_lta:
            m = ensemble_result.sta_lta_result.valid_mask
            if np.any(m):
                sta_order = np.argsort(x_coords[m])
                fig.add_trace(
                    go.Scatter(
                        x=x_coords[m][sta_order],
                        y=ensemble_result.sta_lta_result.pick_times_s[m][sta_order] * 1000.0,
                        mode="lines+markers",
                        name="STA/LTA",
                        line=dict(color="#0284c7", width=1.2, dash="dot"),
                        marker=dict(symbol="diamond-open", size=7, color="#0284c7"),
                    )
                )

        if cfg.show_aic:
            m = ensemble_result.aic_result.valid_mask
            if np.any(m):
                aic_order = np.argsort(x_coords[m])
                fig.add_trace(
                    go.Scatter(
                        x=x_coords[m][aic_order],
                        y=ensemble_result.aic_result.pick_times_s[m][aic_order] * 1000.0,
                        mode="lines+markers",
                        name="AIC",
                        line=dict(color="#ea580c", width=1.2, dash="dash"),
                        marker=dict(symbol="square-open", size=7, color="#ea580c"),
                    )
                )

        if cfg.show_hybrid:
            valid = ensemble_result.valid_mask
            if np.any(valid):
                order = np.argsort(x_coords[valid])
                fig.add_trace(
                    go.Scatter(
                        x=x_coords[valid][order],
                        y=ensemble_result.pick_times_s[valid][order] * 1000.0,
                        mode="lines",
                        name="Hybrid+Physics Curve",
                        line=dict(color="#111827", width=2.0),
                        hoverinfo="skip",
                    )
                )

            level_symbols = (("high", "circle"), ("medium", "diamond"), ("low", "triangle-up"))
            for level, symbol in level_symbols:
                idxs = [
                    i
                    for i in range(gather.n_traces)
                    if bool(valid[i]) and ensemble_result.confidence_levels[i] == level
                ]
                if not idxs:
                    continue
                idx_arr = np.asarray(idxs, dtype=np.int64)
                hover_text = [
                    (
                        f"Trace {i} | Pick: {ensemble_result.pick_times_s[i] * 1000.0:.2f} ms<br>"
                        f"Conf: {ensemble_result.confidence_scores[i]:.2f} ({level})<br>"
                        f"SNR: {ensemble_result.local_snr_db[i]:.1f} dB | "
                        f"Flag: {ensemble_result.flagged_reasons[i] or 'none'}"
                    )
                    for i in idxs
                ]
                fig.add_trace(
                    go.Scatter(
                        x=x_coords[idx_arr],
                        y=ensemble_result.pick_times_s[idx_arr] * 1000.0,
                        mode="markers",
                        name=f"Hybrid ({level})",
                        marker=dict(
                            color=CONFIDENCE_COLORS[level],
                            size=9,
                            symbol=symbol,
                            line=dict(color="#ffffff", width=1.0),
                        ),
                        text=hover_text,
                        hovertemplate="%{text}<extra></extra>",
                    )
                )

        # Mark dead / corrupted channels prominently at top axis
        faulty = sorted(
            set(ensemble_result.qc.dead_indices) | set(ensemble_result.qc.corrupted_indices)
        )
        if faulty:
            f_arr = np.asarray(faulty, dtype=np.int64)
            f_labels = [
                "Dead channel" if i in set(ensemble_result.qc.dead_indices) else "Corrupted channel"
                for i in faulty
            ]
            fig.add_trace(
                go.Scatter(
                    x=x_coords[f_arr],
                    y=np.full(f_arr.size, t_min_ms + 0.02 * (t_max_ms - t_min_ms)),
                    mode="markers",
                    name="Dead / Corrupted Channel",
                    marker=dict(symbol="x", size=11, color="#dc2626", line=dict(width=2)),
                    text=[f"Trace {i}: {lbl}" for i, lbl in zip(faulty, f_labels, strict=True)],
                    hovertemplate="%{text}<extra></extra>",
                )
            )

    if manual_overrides_ms:
        ov_indices = [i for i in sorted(manual_overrides_ms) if 0 <= i < gather.n_traces]
        if ov_indices:
            fig.add_trace(
                go.Scatter(
                    x=[float(x_coords[i]) for i in ov_indices],
                    y=[float(manual_overrides_ms[i]) for i in ov_indices],
                    mode="markers",
                    name="Manual HIL Override",
                    marker=dict(
                        symbol="star",
                        size=12,
                        color="#a21caf",
                        line=dict(color="#ffffff", width=1.0),
                    ),
                )
            )

    fig.update_layout(
        title=dict(text=cfg.title, y=0.98, yanchor="top"),
        xaxis_title=x_label,
        yaxis_title="Time (ms)",
        yaxis=dict(range=[t_max_ms, t_min_ms]),  # t=0 at top, increasing downward
        template="plotly_white",
        legend=dict(orientation="h", yanchor="top", y=-0.14, xanchor="left", x=0.0),
        margin=dict(l=60, r=40, t=55, b=85),
    )
    return fig


def plot_average_spectrum(
    spectrum: AverageSpectrumResult,
    *,
    notch_freq_hz: float | None = 50.0,
) -> go.Figure:
    """Plot raw vs. preprocessed gather-averaged FFT power spectrum (dB)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=spectrum.frequencies_hz,
            y=spectrum.raw_power_db,
            mode="lines",
            name=f"Raw (peak {spectrum.dominant_freq_raw_hz:.1f} Hz)",
            line=dict(color="#94a3b8", width=1.6, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=spectrum.frequencies_hz,
            y=spectrum.processed_power_db,
            mode="lines",
            name=f"Processed (peak {spectrum.dominant_freq_processed_hz:.1f} Hz)",
            line=dict(color="#2563eb", width=2.2),
        )
    )
    if (
        notch_freq_hz is not None
        and spectrum.frequencies_hz.size > 0
        and float(spectrum.frequencies_hz[0]) <= notch_freq_hz <= float(spectrum.frequencies_hz[-1])
    ):
        fig.add_vline(
            x=notch_freq_hz,
            line_dash="dot",
            line_color="#dc2626",
            annotation_text=f"{notch_freq_hz:.0f} Hz Hum",
            annotation_position="top right",
        )
    fig.update_layout(
        title=f"Average FFT Power Spectrum ({spectrum.n_traces_used} live traces)",
        xaxis_title="Frequency (Hz)",
        yaxis_title="Normalized Power (dB)",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
    )
    return fig


def plot_single_trace_xai(
    trace_processed: NDArray[np.float64],
    sampling_rate_hz: float,
    *,
    trace_index: int = 0,
    start_time_s: float = 0.0,
    trace_raw: NDArray[np.float64] | None = None,
    ml_probabilities: NDArray[np.float64] | None = None,
    sta_lta_pick_ms: float | None = None,
    aic_pick_ms: float | None = None,
    final_pick_ms: float | None = None,
    confidence_level: str | None = None,
) -> go.Figure:
    """Create a 4-panel single-trace Explainable AI (XAI) diagnostic plot.

    Panels (synchronized time axis in ms):
    1. Processed (and optional raw) waveform with vertical pick markers
    2. STFT Time-Frequency Spectrogram (dB)
    3. LightGBM onset probability `P(first_break)`
    4. Classic STA/LTA ratio & normalized Maeda AIC curve
    """
    x = np.asarray(trace_processed, dtype=np.float64)
    t0_ms = float(start_time_s) * 1000.0
    time_ms = t0_ms + (np.arange(x.size, dtype=np.float64) / sampling_rate_hz) * 1000.0

    spec = compute_trace_spectrogram(x, sampling_rate_hz=sampling_rate_hz, trace_index=trace_index)
    stalta = compute_sta_lta_curve(x, sampling_rate_hz=sampling_rate_hz)

    aic_cfg = AICConfig()
    aic_lo, aic_hi = _resolve_aic_window(x, sampling_rate_hz=sampling_rate_hz, cfg=aic_cfg)
    aic_margin = max(int(round(aic_cfg.min_margin_s * sampling_rate_hz)), 4)
    aic_norm = np.full(x.size, np.nan, dtype=np.float64)
    if aic_hi - aic_lo > 2 * aic_margin + 1:
        aic_win = compute_aic_curve(x[aic_lo:aic_hi], min_margin_samples=aic_margin)
        aic_finite = np.isfinite(aic_win)
        if np.any(aic_finite):
            vals = aic_win[aic_finite]
            span = max(float(np.max(vals) - np.min(vals)), 1e-9)
            norm_win = np.full_like(aic_win, np.nan)
            norm_win[aic_finite] = (vals - float(np.min(vals))) / span
            aic_norm[aic_lo:aic_hi] = norm_win

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.28, 0.28, 0.22, 0.22],
        subplot_titles=(
            f"Trace #{trace_index} Waveform & Picks",
            "STFT Time-Frequency Spectrogram (dB)",
            "LightGBM Onset Probability P(first_break)",
            "Classic STA/LTA Ratio & Normalized AIC",
        ),
    )

    if trace_raw is not None and trace_raw.size == x.size:
        raw_peak = max(float(np.max(np.abs(trace_raw))), 1e-12)
        fig.add_trace(
            go.Scatter(
                x=time_ms,
                y=trace_raw / raw_peak,
                mode="lines",
                name="Raw (norm)",
                line=dict(color="#cbd5e1", width=1.0),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=time_ms,
            y=x,
            mode="lines",
            name="Processed Trace",
            line=dict(color="#0f172a", width=1.5),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Heatmap(
            x=t0_ms + spec.times_s * 1000.0,
            y=spec.frequencies_hz,
            z=spec.power_db,
            colorscale="Viridis",
            zmin=-60.0,
            zmax=0.0,
            showscale=False,
            name="STFT (dB)",
        ),
        row=2,
        col=1,
    )

    probs = (
        np.asarray(ml_probabilities, dtype=np.float64)
        if ml_probabilities is not None
        else np.zeros_like(x)
    )
    fig.add_trace(
        go.Scatter(
            x=time_ms,
            y=probs,
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(22, 163, 74, 0.20)",
            line=dict(color="#16a34a", width=1.8),
            name="P(first_break)",
        ),
        row=3,
        col=1,
    )

    stalta_peak = max(float(np.max(stalta)), 1e-9)
    fig.add_trace(
        go.Scatter(
            x=time_ms,
            y=stalta / stalta_peak,
            mode="lines",
            line=dict(color="#0284c7", width=1.5),
            name="STA/LTA (norm)",
        ),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=time_ms,
            y=aic_norm,
            mode="lines",
            line=dict(color="#ea580c", width=1.4, dash="dash"),
            name="AIC (norm, min=pick)",
        ),
        row=4,
        col=1,
    )
    if aic_hi > aic_lo + 1 and x.size > 1:
        fig.add_vrect(
            x0=float(time_ms[aic_lo]),
            x1=float(time_ms[min(aic_hi - 1, x.size - 1)]),
            fillcolor="rgba(234, 88, 12, 0.08)",
            line_width=0,
            row=4,
            col=1,
        )

    # Synchronized vertical pick lines across all 4 panels
    markers: list[tuple[float | None, str, str, str]] = [
        (sta_lta_pick_ms, "#0284c7", "dot", "STA/LTA"),
        (aic_pick_ms, "#ea580c", "dash", "AIC"),
        (
            final_pick_ms,
            CONFIDENCE_COLORS.get(confidence_level or "high", "#16a34a"),
            "solid",
            f"Final ({confidence_level or 'pick'})",
        ),
    ]
    for pick_ms, color, dash, label in markers:
        if pick_ms is None or not np.isfinite(pick_ms):
            continue
        for row_i in (1, 2, 3, 4):
            if row_i == 1:
                fig.add_vline(
                    x=pick_ms,
                    line_color=color,
                    line_dash=dash,
                    line_width=2.0 if dash == "solid" else 1.2,
                    annotation_text=label,
                    annotation_position="top right",
                    row=row_i,
                    col=1,
                )
            else:
                fig.add_vline(
                    x=pick_ms,
                    line_color=color,
                    line_dash=dash,
                    line_width=2.0 if dash == "solid" else 1.2,
                    row=row_i,
                    col=1,
                )

    fig.update_yaxes(title_text="Amp", row=1, col=1)
    fig.update_yaxes(title_text="Freq (Hz)", row=2, col=1)
    fig.update_yaxes(title_text="Prob", range=[0.0, 1.05], row=3, col=1)
    fig.update_yaxes(title_text="Norm", row=4, col=1)
    fig.update_xaxes(title_text="Time (ms)", row=4, col=1)
    fig.update_layout(
        height=780,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="left", x=0.0),
        margin=dict(l=60, r=30, t=55, b=80),
    )
    return fig


def plot_tx_and_velocity_model(
    model: RefractionModel,
    *,
    vs30_result: Vs30Result | None = None,
) -> go.Figure:
    """Create a 2-panel plot: t-x traveltime fit (left) and 2D subsurface velocity-depth (right)."""
    vel_label = "Vs" if model.wave_type == "SH" else "Vp"
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.52, 0.48],
        horizontal_spacing=0.10,
        subplot_titles=(
            f"t-x Traveltime Inversion (RMSE={model.rmse_ms:.2f} ms, R²={model.r_squared:.4f})",
            f"2D Subsurface {vel_label} Velocity-Depth Model (30 m Vs30 Ref)",
        ),
    )

    layer_palette = ("#2563eb", "#059669", "#d97706", "#7c3aed")

    # Left panel: observed picks per layer + fitted curve + crossovers
    for layer_idx in range(model.n_layers):
        m = model.layer_assignments == layer_idx
        if not np.any(m):
            continue
        vel = model.layers[layer_idx].velocity_m_s
        fig.add_trace(
            go.Scatter(
                x=model.offsets_m[m],
                y=model.observed_times_s[m] * 1000.0,
                mode="markers",
                name=f"Layer {layer_idx + 1} ({vel_label}={vel:.0f} m/s)",
                marker=dict(size=8, color=layer_palette[layer_idx % len(layer_palette)]),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=model.offsets_m,
            y=model.predicted_times_s * 1000.0,
            mode="lines",
            name="Fitted t-x Model",
            line=dict(color="#111827", width=2.2),
        ),
        row=1,
        col=1,
    )

    for idx, x_co in enumerate(model.crossover_distances_m):
        fig.add_vline(
            x=x_co,
            line_dash="dot",
            line_color="#64748b",
            annotation_text=f"Xc{idx + 1}={x_co:.1f}m",
            annotation_position="bottom right",
            row=1,
            col=1,
        )

    # Right panel: 2D layered subsurface velocity cross-section (depth downward)
    max_depth = max(34.0, model.resolved_depth_m + 6.0)
    x_min = float(np.min(model.offsets_m))
    x_max = float(np.max(model.offsets_m))
    if x_max <= x_min:
        x_max = x_min + 20.0

    fill_palette = (
        "rgba(59, 130, 246, 0.28)",
        "rgba(16, 185, 129, 0.32)",
        "rgba(245, 158, 11, 0.35)",
        "rgba(139, 92, 246, 0.35)",
    )

    for idx, layer in enumerate(model.layers):
        z_top = layer.top_depth_m
        z_bot = layer.bottom_depth_m if layer.bottom_depth_m is not None else max_depth
        fig.add_trace(
            go.Scatter(
                x=[x_min, x_max, x_max, x_min, x_min],
                y=[z_top, z_top, z_bot, z_bot, z_top],
                fill="toself",
                fillcolor=fill_palette[idx % len(fill_palette)],
                line=dict(color="#1e293b", width=1.2),
                mode="lines",
                showlegend=False,
                hovertemplate=(
                    f"Layer {layer.layer_index}: {vel_label}={layer.velocity_m_s:.0f} m/s<br>"
                    f"Depth: {z_top:.1f} - {z_bot:.1f} m<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )
        z_mid = 0.5 * (z_top + min(z_bot, max_depth))
        thick_str = (
            f"h={layer.thickness_m:.1f} m" if layer.thickness_m is not None else "half-space"
        )
        fig.add_annotation(
            x=0.5 * (x_min + x_max),
            y=z_mid,
            text=(
                f"<b>L{layer.layer_index}: {vel_label} = "
                f"{layer.velocity_m_s:.0f} m/s</b> ({thick_str})"
            ),
            showarrow=False,
            font=dict(size=11, color="#0f172a"),
            row=1,
            col=2,
        )

    # Mandatory 30 m Vs30 reference horizon
    vs30_note = (
        f"30 m Ref | Vs30 = {vs30_result.vs30_m_s:.1f} m/s"
        if vs30_result is not None
        else "30 m Vs30 Reference Depth"
    )
    fig.add_hline(
        y=30.0,
        line_dash="dash",
        line_color="#dc2626",
        line_width=2.0,
        annotation_text=vs30_note,
        annotation_position="top right",
        row=1,
        col=2,
    )

    fig.update_xaxes(title_text="Offset (m)", row=1, col=1)
    fig.update_yaxes(title_text="Arrival Time (ms)", row=1, col=1)
    fig.update_xaxes(title_text="Spread Position (m)", range=[x_min, x_max], row=1, col=2)
    fig.update_yaxes(title_text="Depth (m)", range=[max_depth, 0.0], row=1, col=2)

    fig.update_layout(
        height=480,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.06, x=0.0),
        margin=dict(l=60, r=40, t=90, b=50),
    )
    return fig


def export_gather_png(
    gather: SeismicGather,
    *,
    ensemble_result: EnsemblePickResult | None = None,
    display_config: SeismicDisplayConfig | None = None,
    dpi: int = 300,
    output_path: str | Path | None = None,
) -> bytes:
    """Render a publication-grade 300 DPI static PNG seismogram via headless Matplotlib."""
    if dpi < 72:
        raise ValueError("dpi must be >= 72.")

    cfg = display_config if display_config is not None else SeismicDisplayConfig()
    time_ms = gather.time_axis_s * 1000.0
    x_coords, x_label, dx = _resolve_x_axis(gather)

    t_min_ms = float(time_ms[0])
    t_max_ms = float(time_ms[-1])
    if cfg.time_window_ms is not None:
        t_min_ms = max(t_min_ms, cfg.time_window_ms[0])
        t_max_ms = min(t_max_ms, cfg.time_window_ms[1])

    win_mask = (time_ms >= t_min_ms) & (time_ms <= t_max_ms)
    if int(np.sum(win_mask)) < 2:
        win_mask = np.ones_like(time_ms, dtype=np.bool_)

    t_view = time_ms[win_mask]
    traces_view = gather.traces[:, win_mask]
    clip_val = _compute_clip_limit(traces_view, cfg.clip_percentile)
    z_disp = _apply_display_clip(traces_view, cfg.gain, clip_val, soft_clip=cfg.soft_clip)

    fig = Figure(figsize=(10.0, 6.0), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    if cfg.view_mode in ("density", "hybrid"):
        x_sort = np.argsort(x_coords, kind="mergesort")
        x_sorted = x_coords[x_sort]
        z_sorted = z_disp[x_sort]
        x_edges = _compute_edges_from_centers(x_sorted, dx)
        dt_ms = float(t_view[1] - t_view[0]) if t_view.size > 1 else 1.0
        t_edges = _compute_edges_from_centers(t_view, dt_ms)
        im = ax.pcolormesh(
            x_edges,
            t_edges,
            z_sorted.T,
            cmap="RdBu_r",
            vmin=-clip_val,
            vmax=clip_val,
            shading="flat",
            alpha=0.82 if cfg.view_mode == "hybrid" else 1.0,
        )
        clip_lbl = "tanh soft-clip" if cfg.soft_clip else f"p{cfg.clip_percentile:.0f} clip"
        fig.colorbar(im, ax=ax, label=f"Amplitude ({clip_lbl})", shrink=0.8)

    if cfg.view_mode in ("wiggle", "hybrid"):
        wiggle_scale = 0.45 * dx * cfg.gain / clip_val
        for i in range(gather.n_traces):
            x0 = float(x_coords[i])
            disp = np.clip(traces_view[i] * wiggle_scale, -0.48 * dx, 0.48 * dx)
            xs = x0 + disp
            ax.plot(xs, t_view, color="#0f172a", linewidth=0.75)
            if cfg.view_mode == "wiggle":
                ax.fill_betweenx(
                    t_view,
                    x0,
                    xs,
                    where=xs >= x0,
                    facecolor="#1e293b",
                    alpha=0.72,
                    interpolate=True,
                )

    if ensemble_result is not None and cfg.show_hybrid:
        valid = ensemble_result.valid_mask
        if np.any(valid):
            order = np.argsort(x_coords[valid])
            ax.plot(
                x_coords[valid][order],
                ensemble_result.pick_times_s[valid][order] * 1000.0,
                color="#111827",
                linewidth=1.5,
                label="Hybrid+Physics",
            )
            for level in ("high", "medium", "low"):
                idxs = [
                    i
                    for i in range(gather.n_traces)
                    if bool(valid[i]) and ensemble_result.confidence_levels[i] == level
                ]
                if idxs:
                    idx_arr = np.asarray(idxs, dtype=np.int64)
                    ax.scatter(
                        x_coords[idx_arr],
                        ensemble_result.pick_times_s[idx_arr] * 1000.0,
                        c=CONFIDENCE_COLORS[level],
                        edgecolors="#ffffff",
                        linewidths=0.6,
                        s=36,
                        zorder=5,
                        label=f"Conf: {level}",
                    )
        ax.legend(loc="lower right", framealpha=0.9, fontsize=8)

    ax.set_title(cfg.title, fontsize=11, fontweight="bold")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Time (ms)")
    ax.set_ylim(t_max_ms, t_min_ms)  # t = 0 at top
    ax.grid(True, linestyle=":", alpha=0.35)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    png_bytes = buf.getvalue()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(png_bytes)

    return png_bytes


def export_velocity_model_png(
    offsets_m: NDArray[np.float64],
    observed_times_ms: NDArray[np.float64],
    predicted_times_ms: NDArray[np.float64],
    layers: tuple[dict[str, float | int | str | bool | None], ...],
    *,
    wave_type: str = "P",
    crossover_distances_m: tuple[float, ...] = (),
    rmse_ms: float = 0.0,
    r_squared: float = 1.0,
    vs30_m_s: float | None = None,
    dpi: int = 250,
    figsize: tuple[float, float] = (10.5, 4.2),
) -> bytes:
    """Export a 2-panel t-x traveltime + 2D subsurface velocity-depth PNG via Matplotlib Agg."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    vel_label = "Vs" if wave_type == "SH" else "Vp"
    fig = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(fig)
    ax1, ax2 = fig.subplots(1, 2)

    # Left: t-x traveltime inversion
    x = np.asarray(offsets_m, dtype=np.float64)
    t_obs = np.asarray(observed_times_ms, dtype=np.float64)
    t_pred = np.asarray(predicted_times_ms, dtype=np.float64)
    order = np.argsort(x)
    ax1.scatter(x, t_obs, c="#2563eb", edgecolors="#ffffff", s=34, zorder=4, label="Observed Picks")
    ax1.plot(
        x[order],
        t_pred[order],
        color="#0f172a",
        linewidth=2.0,
        zorder=3,
        label="Fitted Model",
    )
    for idx, x_co in enumerate(crossover_distances_m):
        ax1.axvline(x_co, color="#64748b", linestyle=":", linewidth=1.2)
        ax1.text(
            x_co,
            float(np.min(t_obs)) if t_obs.size else 0.0,
            f" Xc{idx + 1}={x_co:.1f}m",
            fontsize=7.5,
            color="#475569",
            verticalalignment="bottom",
        )
    ax1.set_title(
        f"t-x Inversion (RMSE={rmse_ms:.2f} ms, R²={r_squared:.4f})",
        fontsize=10,
        fontweight="bold",
    )
    ax1.set_xlabel("Offset (m)", fontsize=9)
    ax1.set_ylabel("Arrival Time (ms)", fontsize=9)
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=8, framealpha=0.9)

    # Right: 2D layered subsurface cross-section (depth increasing downward)
    resolved_depth = 0.0
    for ly in layers:
        bot = ly.get("bottom_depth_m")
        if isinstance(bot, (int, float)):
            resolved_depth = max(resolved_depth, float(bot))
    max_depth = max(34.0, resolved_depth + 6.0)
    x_min = float(np.min(x)) if x.size else 0.0
    x_max = float(np.max(x)) if x.size else 50.0
    if x_max <= x_min:
        x_max = x_min + 20.0

    fill_colors = ("#bfdbfe", "#a7f3d0", "#fde68a", "#ddd6fe")
    for idx, ly in enumerate(layers):
        z_top = float(ly.get("top_depth_m") or 0.0)
        raw_bot = ly.get("bottom_depth_m")
        z_bot = float(raw_bot) if isinstance(raw_bot, (int, float)) else max_depth
        vel = float(ly.get("velocity_m_s") or 0.0)
        rect = Rectangle(
            (x_min, z_top),
            x_max - x_min,
            max(z_bot - z_top, 0.5),
            facecolor=fill_colors[idx % len(fill_colors)],
            edgecolor="#334155",
            linewidth=0.8,
            alpha=0.75,
        )
        ax2.add_patch(rect)
        thk = ly.get("thickness_m")
        thk_str = f"h={float(thk):.1f} m" if isinstance(thk, (int, float)) else "half-space"
        ax2.text(
            0.5 * (x_min + x_max),
            0.5 * (z_top + z_bot),
            f"L{idx + 1}: {vel_label}={vel:.0f} m/s ({thk_str})",
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
        )

    ax2.axhline(30.0, color="#dc2626", linestyle="--", linewidth=1.4)
    vs_tag = f"Vs30 = {vs30_m_s:.1f} m/s" if vs30_m_s is not None else "30 m Vs30 Ref"
    ax2.text(
        x_max,
        29.2,
        f"{vs_tag} ",
        ha="right",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        color="#b91c1c",
    )
    ax2.set_xlim(x_min, x_max)
    ax2.set_ylim(max_depth, 0.0)  # Depth increases downward
    ax2.set_title(
        f"2D Subsurface {vel_label} Velocity-Depth Profile",
        fontsize=10,
        fontweight="bold",
    )
    ax2.set_xlabel("Spread Distance (m)", fontsize=9)
    ax2.set_ylabel("Depth (m)", fontsize=9)
    ax2.grid(True, linestyle=":", alpha=0.35)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    return buf.getvalue()
