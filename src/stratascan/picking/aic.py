"""Classic Maeda (1985) Akaike Information Criterion (AIC) first-break picker.

Computes the O(N) vectorized AIC curve inside an automatically focused arrival window
(or full trace) to pinpoint the variance change-point at first-arrival onset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from stratascan.io.reader import SeismicGather
from stratascan.picking.base import PickResult
from stratascan.picking.sta_lta import STALTAConfig, compute_sta_lta_curve

WaveType = Literal["P", "SH"]


@dataclass(frozen=True)
class AICConfig:
    """Configuration for the Maeda (1985) AIC first-break picker."""

    # Automatically focus window around the FIRST significant energy onset (avoiding ground roll)
    use_auto_window: bool = True
    sta_window_s: float = 0.010
    lta_window_s: float = 0.040
    envelope_window_s: float = 0.008
    pre_peak_window_s: float = 0.050
    post_peak_window_s: float = 0.018
    onset_trigger_threshold: float = 7.5

    # Minimum boundary margin inside the analysis window to avoid degenerate variances
    min_margin_s: float = 0.0025

    # Optional explicit search window `(start_s, end_s)` overriding automatic windowing
    search_window_s: tuple[float, float] | None = None

    @classmethod
    def for_wave_type(cls, wave_type: WaveType) -> AICConfig:
        """Return wave-type-calibrated Maeda AIC windowing configuration."""
        if wave_type == "SH":
            return cls(
                sta_window_s=0.020,
                lta_window_s=0.080,
                envelope_window_s=0.015,
                pre_peak_window_s=0.080,
                post_peak_window_s=0.030,
                onset_trigger_threshold=6.0,
            )
        if wave_type == "P":
            return cls()
        raise ValueError(f"Unsupported wave_type '{wave_type}'. Expected 'P' or 'SH'.")

    def __post_init__(self) -> None:
        if self.sta_window_s <= 0.0 or self.lta_window_s <= self.sta_window_s:
            raise ValueError("Window bounds must satisfy 0 < sta_window_s < lta_window_s.")
        if self.envelope_window_s <= 0.0:
            raise ValueError("envelope_window_s must be strictly positive.")
        if self.pre_peak_window_s <= 0.0 or self.post_peak_window_s <= 0.0:
            raise ValueError("pre_peak_window_s and post_peak_window_s must be strictly positive.")
        if self.min_margin_s <= 0.0:
            raise ValueError("min_margin_s must be strictly positive.")
        if self.search_window_s is not None:
            t_start, t_end = self.search_window_s
            if t_start < 0.0 or t_end <= t_start:
                raise ValueError(f"Invalid search_window_s: {self.search_window_s}.")


def compute_aic_curve(
    segment: NDArray[np.float64],
    *,
    min_margin_samples: int = 4,
) -> NDArray[np.float64]:
    """Compute Maeda's (1985) AIC function in O(N) time using cumulative sums.

    `AIC(k) = k * log(Var(x[:k])) + (N - k - 1) * log(Var(x[k:]))`
    Entries within `min_margin_samples` of either boundary are filled with `np.inf`.
    """
    x = np.asarray(segment, dtype=np.float64)
    n = x.size
    aic = np.full(n, np.inf, dtype=np.float64)
    margin = max(min_margin_samples, 2)
    if n <= 2 * margin + 1 or float(np.ptp(x)) == 0.0:
        return aic

    # Remove mean for numerical stability in variance cumulative sums
    x0 = x - float(np.mean(x))
    csum = np.empty(n + 1, dtype=np.float64)
    csum2 = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    csum2[0] = 0.0
    np.cumsum(x0, out=csum[1:])
    np.cumsum(x0 * x0, out=csum2[1:])

    k = np.arange(margin, n - margin, dtype=np.int64)
    n_left = k.astype(np.float64)
    n_right = (n - k).astype(np.float64)

    mean_left = csum[k] / n_left
    var_left = (csum2[k] / n_left) - (mean_left * mean_left)

    sum_right = csum[n] - csum[k]
    sum2_right = csum2[n] - csum2[k]
    mean_right = sum_right / n_right
    var_right = (sum2_right / n_right) - (mean_right * mean_right)

    # Variance floor prevents log(0) on exact noise-free pre-arrival segments
    total_var = float(np.var(x0))
    eps = max(1e-12 * total_var, 1e-24)
    var_left = np.maximum(var_left, eps)
    var_right = np.maximum(var_right, eps)

    aic[k] = n_left * np.log(var_left) + np.maximum(n_right - 1.0, 1.0) * np.log(var_right)
    return aic


def _resolve_aic_window(
    trace: NDArray[np.float64],
    sampling_rate_hz: float,
    cfg: AICConfig,
) -> tuple[int, int]:
    """Determine `[win_start, win_end)` indices for AIC evaluation.

    Centers the window on the FIRST significant energy onset (via backward-LTA / forward-STA)
    so higher-amplitude surface waves (ground roll) arriving later do not hijack the AIC window.
    Falls back to global energy-envelope peak on very low-SNR traces with no clear trigger.
    """
    n = trace.size
    margin = max(int(round(cfg.min_margin_s * sampling_rate_hz)), 4)

    if cfg.search_window_s is not None:
        lo = max(0, int(np.floor(cfg.search_window_s[0] * sampling_rate_hz)))
        hi = min(n, int(np.ceil(cfg.search_window_s[1] * sampling_rate_hz)))
        return lo, hi

    if not cfg.use_auto_window:
        return 0, n

    sta_cfg = STALTAConfig(
        sta_window_s=cfg.sta_window_s,
        lta_window_s=cfg.lta_window_s,
        min_lta_s=max(cfg.min_margin_s, 0.0025),
        water_level_ratio=0.25,
    )
    ratio = compute_sta_lta_curve(trace, sampling_rate_hz=sampling_rate_hz, config=sta_cfg)
    above = np.flatnonzero(ratio >= cfg.onset_trigger_threshold)

    if above.size > 0:
        first_cross = int(above[0])
        n_sta = max(int(round(sta_cfg.sta_window_s * sampling_rate_hz)), 3)
        local_end = min(n, first_cross + n_sta + 1)
        anchor_idx = first_cross + int(np.argmax(ratio[first_cross:local_end]))
    else:
        env_samples = max(int(round(cfg.envelope_window_s * sampling_rate_hz)), 3)
        sq = trace * trace
        energy_env = ndimage.uniform_filter1d(sq, size=env_samples, mode="nearest")
        anchor_idx = int(np.argmax(energy_env))

    pre_samples = max(int(round(cfg.pre_peak_window_s * sampling_rate_hz)), margin * 2)
    post_samples = max(int(round(cfg.post_peak_window_s * sampling_rate_hz)), margin * 2)

    lo = max(0, anchor_idx - pre_samples)
    hi = min(n, anchor_idx + post_samples)

    if hi - lo <= 2 * margin + 4:
        return 0, n
    return lo, hi


def pick_trace_aic(
    trace: NDArray[np.float64],
    sampling_rate_hz: float,
    config: AICConfig | None = None,
) -> tuple[int, float, float]:
    """Pick first-break sample index, time (s), and quality score for a single trace.

    Returns `(-1, np.nan, 0.0)` for dead or invalid traces.
    """
    cfg = config if config is not None else AICConfig()
    x = np.asarray(trace, dtype=np.float64)
    n = x.size
    if n == 0 or float(np.ptp(x)) == 0.0:
        return -1, float("nan"), 0.0

    margin = max(int(round(cfg.min_margin_s * sampling_rate_hz)), 4)
    lo, hi = _resolve_aic_window(x, sampling_rate_hz=sampling_rate_hz, cfg=cfg)
    if hi - lo <= 2 * margin + 1:
        return -1, float("nan"), 0.0

    aic = compute_aic_curve(x[lo:hi], min_margin_samples=margin)
    finite_mask = np.isfinite(aic)
    if not np.any(finite_mask):
        return -1, float("nan"), 0.0

    local_idx = int(np.argmin(aic))
    pick_idx = lo + local_idx

    # Quality score based on depth of AIC minimum relative to window median per sample
    finite_vals = aic[finite_mask]
    aic_drop = float(np.median(finite_vals) - aic[local_idx])
    normalized_drop = max(aic_drop / max(float(finite_vals.size), 1.0), 0.0)
    score = float(1.0 - np.exp(-normalized_drop / 0.5))

    return pick_idx, pick_idx / sampling_rate_hz, score


def pick_gather_aic(
    gather: SeismicGather,
    config: AICConfig | None = None,
    *,
    valid_mask: NDArray[np.bool_] | None = None,
) -> PickResult:
    """Run Maeda AIC first-break picking across every trace in a `SeismicGather`."""
    cfg = config if config is not None else AICConfig()
    n_traces = gather.n_traces

    pick_times = np.full(n_traces, np.nan, dtype=np.float64)
    pick_samples = np.full(n_traces, -1, dtype=np.int64)
    scores = np.zeros(n_traces, dtype=np.float64)
    picked_mask = np.zeros(n_traces, dtype=np.bool_)

    dead_set = set(gather.dead_trace_indices)

    for i in range(n_traces):
        if i in dead_set:
            continue
        if valid_mask is not None and not bool(valid_mask[i]):
            continue

        sample_idx, time_s, score = pick_trace_aic(
            gather.traces[i],
            sampling_rate_hz=gather.sampling_rate_hz,
            config=cfg,
        )
        if sample_idx >= 0 and np.isfinite(time_s):
            pick_samples[i] = sample_idx
            pick_times[i] = gather.start_time_s + time_s
            scores[i] = score
            picked_mask[i] = True

    return PickResult(
        method="aic",
        pick_times_s=pick_times,
        pick_samples=pick_samples,
        scores=scores,
        valid_mask=picked_mask,
    )
