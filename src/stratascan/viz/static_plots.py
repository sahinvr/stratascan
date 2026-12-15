"""Headless 300 DPI Matplotlib static seismic visualization exporters (Plotly-free)."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from numpy.typing import NDArray

from stratascan.io.reader import SeismicGather
from stratascan.picking.ensemble import EnsemblePickResult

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
    """Return strictly unique x-coordinates (signed/offset if unique, else channel numbers)."""
    if gather.has_valid_offsets:
        raw_x = gather.offsets_m.astype(np.float64)
        # For symmetric split-spread duplicate |offset| values, prefer signed position if valid
        if np.unique(np.round(raw_x, 4)).size < raw_x.size:
            if len(gather.trace_metadata) == gather.n_traces:
                signed = np.array(
                    [
                        float(m.receiver_x_m - m.source_x_m)
                        if (m.receiver_x_m is not None and m.source_x_m is not None)
                        else float("nan")
                        for m in gather.trace_metadata
                    ],
                    dtype=np.float64,
                )
                is_unique_signed = (
                    np.all(np.isfinite(signed))
                    and np.unique(np.round(signed, 4)).size == signed.size
                )
                if is_unique_signed:
                    x = signed
                    label = "Signed Offset (m)"
                else:
                    x = np.arange(1, gather.n_traces + 1, dtype=np.float64)
                    label = "Channel #"
            else:
                x = np.arange(1, gather.n_traces + 1, dtype=np.float64)
                label = "Channel #"
        else:
            x = raw_x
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

    if ensemble_result is not None:
        if cfg.show_sta_lta:
            sta = ensemble_result.sta_lta_result
            if np.any(sta.valid_mask):
                ord_sta = np.argsort(x_coords[sta.valid_mask], kind="mergesort")
                ax.plot(
                    x_coords[sta.valid_mask][ord_sta],
                    sta.pick_times_s[sta.valid_mask][ord_sta] * 1000.0,
                    color="#0284c7",
                    linestyle=":",
                    linewidth=1.2,
                    alpha=0.85,
                    label="STA/LTA",
                )
        if cfg.show_aic:
            aic = ensemble_result.aic_result
            if np.any(aic.valid_mask):
                ord_aic = np.argsort(x_coords[aic.valid_mask], kind="mergesort")
                ax.plot(
                    x_coords[aic.valid_mask][ord_aic],
                    aic.pick_times_s[aic.valid_mask][ord_aic] * 1000.0,
                    color="#ea580c",
                    linestyle="--",
                    linewidth=1.2,
                    alpha=0.85,
                    label="Maeda AIC",
                )
        if cfg.show_hybrid and np.any(ensemble_result.valid_mask):
            valid = ensemble_result.valid_mask
            order = np.argsort(x_coords[valid], kind="mergesort")
            ax.plot(
                x_coords[valid][order],
                ensemble_result.pick_times_s[valid][order] * 1000.0,
                color="#111827",
                linewidth=1.6,
                label="Final Picks",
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
        bad_idx = sorted(
            set(ensemble_result.qc.dead_indices) | set(ensemble_result.qc.corrupted_indices)
        )
        if bad_idx:
            ax.scatter(
                x_coords[bad_idx],
                np.full(len(bad_idx), t_min_ms + 0.03 * (t_max_ms - t_min_ms)),
                marker="x",
                c="#dc2626",
                s=42,
                zorder=6,
                label="Dead / Corrupted",
            )
        if ax.get_legend_handles_labels()[0]:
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
