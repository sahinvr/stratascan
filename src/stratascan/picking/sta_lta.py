"""Classic Short-Term Average / Long-Term Average (STA/LTA) first-break picker.

Uses a causal backward-LTA / forward-STA energy ratio (modified energy ratio style)
so the ratio peak aligns closely with the first-break onset without backward-STA lag.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stratascan.io.reader import SeismicGather
from stratascan.picking.base import PickResult

CharacteristicFunctionMode = Literal["energy", "abs", "allen"]
PickSelectionMode = Literal["first_peak", "max_ratio"]
WaveType = Literal["P", "SH"]


@dataclass(frozen=True)
class STALTAConfig:
    """Configuration for the classic STA/LTA first-break picker."""

    sta_window_s: float = 0.010
    lta_window_s: float = 0.040
    min_lta_s: float = 0.0025
    trigger_threshold: float = 4.5
    min_trigger_duration_s: float = 0.002
    cf_mode: CharacteristicFunctionMode = "energy"
    allen_weight: float = 3.0
    pick_mode: PickSelectionMode = "first_peak"
    water_level_ratio: float = 0.25
    search_window_s: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.sta_window_s <= 0.0 or self.lta_window_s <= 0.0:
            raise ValueError("sta_window_s and lta_window_s must be strictly positive.")
        if self.sta_window_s >= self.lta_window_s:
            raise ValueError("sta_window_s must be strictly less than lta_window_s.")
        if self.min_lta_s <= 0.0:
            raise ValueError("min_lta_s must be strictly positive.")
        if self.trigger_threshold <= 1.0:
            raise ValueError("trigger_threshold must be > 1.0.")
        if self.min_trigger_duration_s < 0.0:
            raise ValueError("min_trigger_duration_s must be >= 0.0.")
        if self.water_level_ratio < 0.0:
            raise ValueError("water_level_ratio must be >= 0.0.")
        if self.search_window_s is not None:
            t_start, t_end = self.search_window_s
            if t_start < 0.0 or t_end <= t_start:
                raise ValueError(f"Invalid search_window_s: {self.search_window_s}.")

    @classmethod
    def for_wave_type(cls, wave_type: WaveType) -> STALTAConfig:
        """Return calibrated STA/LTA defaults for P-wave vs lower-frequency SH-wave gathers."""
        if wave_type == "SH":
            return cls(sta_window_s=0.020, lta_window_s=0.080, trigger_threshold=6.0)
        if wave_type == "P":
            return cls()
        raise ValueError(f"Unsupported wave_type '{wave_type}'. Expected 'P' or 'SH'.")


def compute_characteristic_function(
    trace: NDArray[np.float64],
    *,
    cf_mode: CharacteristicFunctionMode = "energy",
    allen_weight: float = 3.0,
    sampling_rate_hz: float | None = None,
) -> NDArray[np.float64]:
    """Transform a 1D waveform into a non-negative onset-sensitive characteristic function."""
    x = np.asarray(trace, dtype=np.float64)
    if cf_mode == "energy":
        return x * x
    if cf_mode == "abs":
        return np.abs(x)
    if cf_mode == "allen":
        diff = np.empty_like(x)
        diff[0] = 0.0
        diff[1:] = x[1:] - x[:-1]
        if sampling_rate_hz is not None and sampling_rate_hz > 0.0:
            diff = diff * (float(sampling_rate_hz) / 2000.0)
        return (x * x) + allen_weight * (diff * diff)
    raise ValueError(f"Unsupported cf_mode: {cf_mode}")


def compute_sta_lta_curve(
    trace: NDArray[np.float64],
    sampling_rate_hz: float,
    config: STALTAConfig | None = None,
) -> NDArray[np.float64]:
    """Compute the backward-LTA / forward-STA ratio curve for a single 1D trace.

    For sample `i`:
    - `LTA[i]` is the mean of `CF[max(0, i - n_lta) : i]` (strictly pre-arrival background).
    - `STA[i]` is the mean of `CF[i : min(N, i + n_sta)]` (onset energy starting at `i`).
    """
    cfg = config if config is not None else STALTAConfig()
    x = np.asarray(trace, dtype=np.float64)
    n = x.size
    if n == 0 or float(np.ptp(x)) == 0.0:
        return np.zeros(n, dtype=np.float64)

    n_sta = max(int(round(cfg.sta_window_s * sampling_rate_hz)), 2)
    n_lta = max(int(round(cfg.lta_window_s * sampling_rate_hz)), n_sta + 1)
    n_min_lta = max(int(round(cfg.min_lta_s * sampling_rate_hz)), 2)

    if n <= n_min_lta + 2:
        return np.zeros(n, dtype=np.float64)

    cf = compute_characteristic_function(
        x,
        cf_mode=cfg.cf_mode,
        allen_weight=cfg.allen_weight,
        sampling_rate_hz=sampling_rate_hz,
    )
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(cf, out=csum[1:])

    idx = np.arange(n, dtype=np.int64)

    # Backward LTA: [max(0, i - n_lta) : i]
    lta_start = np.maximum(0, idx - n_lta)
    lta_len = np.maximum(idx - lta_start, 1)
    lta = (csum[idx] - csum[lta_start]) / lta_len

    # Forward STA: [i : min(n, i + n_sta)]
    sta_end = np.minimum(n, idx + n_sta)
    sta_len = np.maximum(sta_end - idx, 1)
    sta = (csum[sta_end] - csum[idx]) / sta_len

    # Unbiased 5th-percentile (p05) noise floor on a 20 ms smoothed energy envelope:
    # - 20 ms smoothing keeps the p05 chi-squared quantile stable (~0.66*sigma^2 on white noise),
    #   and scaling by 1.45 yields an approximately unbiased variance estimate (~0.96*sigma^2).
    # - 5th percentile lands inside quiet pre-arrival noise even on 1 s field records where
    #   ground roll + coda occupy 90%+ of the trace.
    n_bg = max(int(round(0.020 * sampling_rate_hz)), n_sta, 16)
    n_bg = min(n_bg, max(n // 2, 2))
    bg_end = np.minimum(n, idx + n_bg)
    bg_len = np.maximum(bg_end - idx, 1)
    bg_env = (csum[bg_end] - csum[idx]) / bg_len
    p05_env = float(np.percentile(bg_env, 5.0))
    med_env = float(np.median(bg_env))
    mean_cf = float(np.mean(cf))
    floor_ref = 1.45 * p05_env if p05_env > 0.0 else (med_env if med_env > 0.0 else mean_cf)
    water_level = cfg.water_level_ratio * floor_ref + 1e-15

    # Shrink short early prefix LTA windows (idx < n_lta) toward `floor_ref` so
    # random noise fluctuations at t=2.5-10 ms do not trigger falsely, while genuine
    # high-SNR near-offset arrivals (t >= 2.5 ms) still trigger immediately.
    lta_eff = (lta_len * lta + (n_lta - lta_len) * floor_ref) / float(n_lta)

    ratio = np.zeros(n, dtype=np.float64)
    valid_end = max(n_min_lta + 1, n - max(n_sta // 2, 1))
    ratio[n_min_lta:valid_end] = sta[n_min_lta:valid_end] / (
        lta_eff[n_min_lta:valid_end] + water_level
    )
    return ratio


def pick_trace_sta_lta(
    trace: NDArray[np.float64],
    sampling_rate_hz: float,
    config: STALTAConfig | None = None,
) -> tuple[int, float, float]:
    """Pick first-break sample index, time (s), and confidence score for a single trace.

    Returns `(-1, np.nan, 0.0)` for dead or too-short traces.
    """
    cfg = config if config is not None else STALTAConfig()
    x = np.asarray(trace, dtype=np.float64)
    n = x.size
    if n == 0 or float(np.ptp(x)) == 0.0:
        return -1, float("nan"), 0.0

    ratio = compute_sta_lta_curve(x, sampling_rate_hz=sampling_rate_hz, config=cfg)
    if float(np.max(ratio)) <= 0.0:
        return -1, float("nan"), 0.0

    lo = 0
    hi = n
    if cfg.search_window_s is not None:
        lo = max(0, int(np.floor(cfg.search_window_s[0] * sampling_rate_hz)))
        hi = min(n, int(np.ceil(cfg.search_window_s[1] * sampling_rate_hz)))
        if hi <= lo + 1:
            return -1, float("nan"), 0.0

    segment = ratio[lo:hi]
    n_sta = max(int(round(cfg.sta_window_s * sampling_rate_hz)), 2)

    if cfg.pick_mode == "first_peak":
        if cfg.min_trigger_duration_s > 0.0:
            k_run = max(2, int(round(cfg.min_trigger_duration_s * sampling_rate_hz)))
        else:
            k_run = 1
        if k_run > 1 and segment.size >= k_run:
            above_mask = (segment >= cfg.trigger_threshold).astype(np.int64)
            run_sums = np.convolve(above_mask, np.ones(k_run, dtype=np.int64), mode="valid")
            above = np.flatnonzero(run_sums >= k_run)
        else:
            above = np.flatnonzero(segment >= cfg.trigger_threshold)
        if above.size > 0:
            first_cross = int(above[0])
            peak_end = min(segment.size, first_cross + n_sta + 1)
            local_offset = int(np.argmax(segment[first_cross:peak_end]))
            pick_idx = lo + first_cross + local_offset
            triggered = True
        else:
            pick_idx = lo + int(np.argmax(segment))
            triggered = False
    elif cfg.pick_mode == "max_ratio":
        pick_idx = lo + int(np.argmax(segment))
        triggered = bool(ratio[pick_idx] >= cfg.trigger_threshold)
    else:
        raise ValueError(f"Unsupported pick_mode: {cfg.pick_mode}")

    peak_ratio = float(ratio[pick_idx])
    # Smoothly map peak STA/LTA ratio into [0, 1] quality score
    excess = max(peak_ratio - 1.0, 0.0)
    score = float(1.0 - np.exp(-excess / max(cfg.trigger_threshold, 1.0)))
    if not triggered:
        score *= 0.5

    return pick_idx, pick_idx / sampling_rate_hz, score


def pick_gather_sta_lta(
    gather: SeismicGather,
    config: STALTAConfig | None = None,
    *,
    valid_mask: NDArray[np.bool_] | None = None,
) -> PickResult:
    """Run STA/LTA first-break picking across every trace in a `SeismicGather`."""
    cfg = config if config is not None else STALTAConfig()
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

        sample_idx, time_s, score = pick_trace_sta_lta(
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
        method="sta_lta",
        pick_times_s=pick_times,
        pick_samples=pick_samples,
        scores=scores,
        valid_mask=picked_mask,
    )
