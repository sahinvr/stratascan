"""Physics-informed spatial coherence and offset-monotonicity filter for first-break picks.

Enforces near-surface seismic refraction physics across a shot gather:
1. Non-decreasing arrival time with increasing source-receiver offset (monotonicity).
2. Physically plausible apparent velocity bounds (`min_velocity_m_s <= dx/dt <= max_velocity_m_s`).
3. Spatial coherence via pairwise velocity-cone consensus + local robust linear regression
   (handling concave 1-, 2-, and 3-layer refraction traveltime curves without forcing a
   single global straight line).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

WaveType = Literal["P", "SH"]


@dataclass(frozen=True)
class PhysicsFilterConfig:
    """Configuration for offset-monotonicity and spatial-coherence outlier filtering."""

    min_velocity_m_s: float = 150.0
    max_velocity_m_s: float = 6500.0
    monotonicity_tolerance_s: float = 0.0015
    outlier_residual_s: float = 0.0040
    mad_multiplier: float = 3.5
    local_window_size: int = 5
    consensus_tolerance_s: float = 0.0045
    min_consensus_fraction: float = 0.45

    def __post_init__(self) -> None:
        if self.min_velocity_m_s <= 0.0 or self.max_velocity_m_s <= self.min_velocity_m_s:
            raise ValueError(
                "Velocity bounds must satisfy 0 < min_velocity_m_s < max_velocity_m_s."
            )
        if self.monotonicity_tolerance_s < 0.0:
            raise ValueError("monotonicity_tolerance_s must be >= 0.")
        if self.outlier_residual_s <= 0.0:
            raise ValueError("outlier_residual_s must be strictly positive.")
        if self.mad_multiplier <= 0.0:
            raise ValueError("mad_multiplier must be strictly positive.")
        if self.local_window_size < 3:
            raise ValueError("local_window_size must be >= 3.")

    @classmethod
    def for_wave_type(cls, wave_type: WaveType) -> PhysicsFilterConfig:
        """Return physically calibrated velocity-cone and tolerance defaults for `P` or `SH`."""
        if wave_type == "SH":
            return cls(
                min_velocity_m_s=55.0,
                max_velocity_m_s=3500.0,
                consensus_tolerance_s=0.0080,
                outlier_residual_s=0.0060,
            )
        if wave_type == "P":
            return cls(
                min_velocity_m_s=150.0,
                max_velocity_m_s=6500.0,
                consensus_tolerance_s=0.0045,
                outlier_residual_s=0.0040,
            )
        raise ValueError(f"Unsupported wave_type '{wave_type}'. Expected 'P' or 'SH'.")


@dataclass(frozen=True)
class PhysicsFilterResult:
    """Output of physics-informed spatial filtering on a gather's first-break picks."""

    filtered_times_s: NDArray[np.float64]
    reference_curve_s: NDArray[np.float64]
    residuals_s: NDArray[np.float64]
    outlier_mask: NDArray[np.bool_]
    monotonicity_violated_mask: NDArray[np.bool_]
    repaired_mask: NDArray[np.bool_]


def _weighted_isotonic_non_decreasing(
    values: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Pool Adjacent Violators Algorithm (PAVA) for weighted non-decreasing regression."""
    n = values.size
    if n <= 1:
        return values.copy()

    # Maintain stack of blocks: [start, end, weighted_sum, weight_sum]
    starts: list[int] = []
    ends: list[int] = []
    w_sums: list[float] = []
    wt_sums: list[float] = []

    for i in range(n):
        w = max(float(weights[i]), 1e-6)
        v = float(values[i])
        starts.append(i)
        ends.append(i)
        w_sums.append(w)
        wt_sums.append(w * v)

        while len(starts) >= 2 and (wt_sums[-2] / w_sums[-2]) > (wt_sums[-1] / w_sums[-1]):
            w_new = w_sums[-2] + w_sums[-1]
            wt_new = wt_sums[-2] + wt_sums[-1]
            ends[-2] = ends[-1]
            w_sums[-2] = w_new
            wt_sums[-2] = wt_new
            starts.pop()
            ends.pop()
            w_sums.pop()
            wt_sums.pop()

    out = np.empty(n, dtype=np.float64)
    for s, e, ws, wts in zip(starts, ends, w_sums, wt_sums, strict=True):
        out[s : e + 1] = wts / ws
    return out


def _weighted_isotonic_min_slowness(
    offsets_sorted: NDArray[np.float64],
    values: NDArray[np.float64],
    weights: NDArray[np.float64],
    min_slowness: float,
) -> NDArray[np.float64]:
    """Project picks onto non-decreasing `(t - x / V_max)` to prevent infinite-velocity plateaus."""
    if values.size <= 1 or min_slowness <= 0.0:
        return _weighted_isotonic_non_decreasing(values, weights)
    shifted = values - min_slowness * offsets_sorted
    projected = _weighted_isotonic_non_decreasing(shifted, weights)
    return projected + min_slowness * offsets_sorted


def _velocity_cone_consensus(
    x: NDArray[np.float64],
    t: NDArray[np.float64],
    w: NDArray[np.float64],
    cfg: PhysicsFilterConfig,
) -> NDArray[np.float64]:
    """Compute weighted fraction of traces physically consistent with each trace."""
    n = x.size
    if n <= 1:
        return np.ones(n, dtype=np.float64)

    max_slowness = 1.0 / cfg.min_velocity_m_s
    min_slowness = 1.0 / cfg.max_velocity_m_s
    tol = cfg.consensus_tolerance_s
    total_w = max(float(np.sum(w)), 1e-9)

    support = np.zeros(n, dtype=np.float64)
    for i in range(n):
        dx = x - x[i]
        dt = t - t[i]
        abs_dx = np.abs(dx)
        sign_dx = np.where(dx >= 0.0, 1.0, -1.0)
        aligned_dt = dt * sign_dx

        # For same-offset traces, arrivals must match within tol; for distinct offsets,
        # apparent slowness must lie inside physical P-wave velocity cone.
        lower = np.where(abs_dx > 1e-6, min_slowness * abs_dx - tol, -tol)
        upper = np.where(abs_dx > 1e-6, max_slowness * abs_dx + tol, tol)
        consistent = (aligned_dt >= lower) & (aligned_dt <= upper)
        support[i] = float(np.sum(w[consistent])) / total_w

    return support


def _weighted_median(values: NDArray[np.float64], weights: NDArray[np.float64]) -> float:
    """Compute weighted median robustly invariant to float-rounding tie permutations."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    sorted_w = weights[order]
    span = abs(float(sorted_vals[-1] - sorted_vals[0])) if sorted_vals.size > 1 else 0.0
    merge_tol = 1e-10 * max(1.0, span)

    unique_vals: list[float] = []
    unique_w: list[float] = []
    for v_raw, w_raw in zip(sorted_vals, sorted_w, strict=True):
        v = float(v_raw)
        w = float(w_raw)
        if unique_vals and abs(v - unique_vals[-1]) <= merge_tol:
            w_prev = unique_w[-1]
            w_tot = w_prev + w
            unique_vals[-1] = (unique_vals[-1] * w_prev + v * w) / w_tot if w_tot > 0.0 else v
            unique_w[-1] = w_tot
        else:
            unique_vals.append(v)
            unique_w.append(w)

    cum_w = np.cumsum(np.asarray(unique_w, dtype=np.float64))
    half = 0.5 * float(cum_w[-1])
    pos = min(int(np.searchsorted(cum_w, half, side="left")), len(unique_vals) - 1)
    if pos + 1 < len(unique_vals) and abs(float(cum_w[pos]) - half) <= 1e-12 * max(half, 1.0):
        return 0.5 * (unique_vals[pos] + unique_vals[pos + 1])
    return unique_vals[pos]


def _fit_local_robust_reference(
    all_offsets_sorted: NDArray[np.float64],
    inlier_x: NDArray[np.float64],
    inlier_t: NDArray[np.float64],
    inlier_w: NDArray[np.float64],
    cfg: PhysicsFilterConfig,
) -> NDArray[np.float64]:
    """Fit a smooth, velocity-bounded local Theil-Sen / RANSAC reference curve `t_ref(x)`."""
    n_all = all_offsets_sorted.size
    n_in = inlier_x.size
    if n_in == 0:
        return np.full(n_all, np.nan, dtype=np.float64)
    if n_in == 1:
        return np.full(n_all, float(inlier_t[0]), dtype=np.float64)

    max_slowness = 1.0 / cfg.min_velocity_m_s
    min_slowness = 1.0 / cfg.max_velocity_m_s

    ref = np.empty(n_all, dtype=np.float64)
    for idx, x0 in enumerate(all_offsets_sorted):
        # Select k_local nearest inliers in offset space with LOESS tricube distance weights
        # so sharp Layer-1 -> Layer-2 refraction crossovers do not pull near-offset direct waves
        # onto the flatter refractor intercept. High-consensus (>= 0.70) or pinned picks anchor
        # their local neighborhood; disagreed/low-confidence boundary points cannot self-leverage.
        dist = np.abs(inlier_x - x0)
        not_self = (dist > 1e-6) | (inlier_w >= 0.70)
        pool = np.flatnonzero(not_self)
        if pool.size < 3:
            pool = np.arange(n_in)
        k_local = min(max(cfg.local_window_size, 3), pool.size)
        # Lexsort guarantees OS/NumPy-independent deterministic tie-breaking on symmetric offsets
        nbr_order = pool[np.lexsort((inlier_x[pool], dist[pool]))[:k_local]]
        nx = inlier_x[nbr_order]
        nt = inlier_t[nbr_order]
        nd = dist[nbr_order]
        max_d = float(np.max(nd))
        if max_d > 1e-6:
            u = np.clip(nd / (max_d * 1.05), 0.0, 1.0)
            dist_w = np.maximum((1.0 - u**3) ** 3, 0.15)
        else:
            dist_w = np.ones_like(nd)
        nw = inlier_w[nbr_order] * dist_w

        # Robust local Theil-Sen slope clamped to physical slowness bounds
        slopes: list[float] = []
        slope_weights: list[float] = []
        for a in range(nx.size):
            for b in range(a + 1, nx.size):
                dx_ab = float(nx[b] - nx[a])
                if abs(dx_ab) > 1e-6:
                    s_ab = float((nt[b] - nt[a]) / dx_ab)
                    slopes.append(s_ab)
                    slope_weights.append(float(nw[a] * nw[b]))

        if slopes:
            slope_arr = np.asarray(slopes, dtype=np.float64)
            sw_arr = np.asarray(slope_weights, dtype=np.float64)
            med_slope = _weighted_median(slope_arr, sw_arr)
            local_slope = float(np.clip(med_slope, min_slowness, max_slowness))
        else:
            local_slope = 0.0

        # Weighted median intercept around x0: t_i - local_slope * (x_i - x0)
        intercepts = nt - local_slope * (nx - x0)
        ref[idx] = _weighted_median(intercepts, nw)

    # Enforce offset monotonicity bounded below by min_slowness = 1 / max_velocity_m_s
    ref = _weighted_isotonic_min_slowness(
        all_offsets_sorted,
        ref,
        np.ones(n_all, dtype=np.float64),
        min_slowness=min_slowness,
    )

    # Enforce physical maximum slowness step between adjacent offsets
    for i in range(1, n_all):
        dx = float(all_offsets_sorted[i] - all_offsets_sorted[i - 1])
        if dx > 0.0:
            max_step = max_slowness * dx
            if ref[i] - ref[i - 1] > max_step:
                ref[i] = ref[i - 1] + max_step

    return ref


def filter_picks_physics(
    offsets_m: NDArray[np.float64],
    pick_times_s: NDArray[np.float64],
    *,
    scores: NDArray[np.float64] | None = None,
    valid_mask: NDArray[np.bool_] | None = None,
    pinned_mask: NDArray[np.bool_] | None = None,
    config: PhysicsFilterConfig | None = None,
) -> PhysicsFilterResult:
    """Detect and repair spatially inconsistent or non-monotonic first-break picks.

    Args:
        offsets_m: Source-receiver offset (m) per trace.
        pick_times_s: Raw first-break pick times (s); `np.nan` for unpicked traces.
        scores: Optional per-trace picker confidence weights in `[0, 1]`.
        valid_mask: Optional boolean mask of traces eligible for picking.
        pinned_mask: Optional boolean mask of human-pinned picks that anchor the
            reference curve without ever being flagged as outliers or modified.
        config: Optional `PhysicsFilterConfig`.

    Returns:
        `PhysicsFilterResult` containing repaired monotonic picks, smooth reference curve,
        signed residuals, and outlier / monotonicity violation masks.
    """
    cfg = config if config is not None else PhysicsFilterConfig()
    x_arr = np.asarray(offsets_m, dtype=np.float64)
    t_arr = np.asarray(pick_times_s, dtype=np.float64)
    n = t_arr.size

    if x_arr.size != n:
        raise ValueError(f"offsets_m length ({x_arr.size}) != pick_times_s length ({n}).")

    elig = (
        np.asarray(valid_mask, dtype=np.bool_)
        if valid_mask is not None
        else np.ones(n, dtype=np.bool_)
    )

    finite_picks = elig & np.isfinite(t_arr) & np.isfinite(x_arr)
    pinned_arr = (
        (np.asarray(pinned_mask, dtype=np.bool_) & finite_picks)
        if pinned_mask is not None
        else np.zeros(n, dtype=np.bool_)
    )
    raw_weights = (
        np.clip(np.asarray(scores, dtype=np.float64), 0.05, 1.0)
        if scores is not None
        else np.ones(n, dtype=np.float64)
    )
    w_arr = np.where(pinned_arr, 2.5, raw_weights)

    reference_curve = np.full(n, np.nan, dtype=np.float64)
    residuals = np.full(n, np.nan, dtype=np.float64)
    filtered = t_arr.copy()
    outlier_mask = np.zeros(n, dtype=np.bool_)
    mono_violated = np.zeros(n, dtype=np.bool_)
    repaired_mask = np.zeros(n, dtype=np.bool_)

    valid_idx = np.flatnonzero(finite_picks)
    if valid_idx.size < 3:
        # Too few picks for spatial coherence modeling; return picks unchanged
        return PhysicsFilterResult(
            filtered_times_s=filtered,
            reference_curve_s=t_arr.copy(),
            residuals_s=np.where(finite_picks, 0.0, np.nan),
            outlier_mask=outlier_mask,
            monotonicity_violated_mask=mono_violated,
            repaired_mask=repaired_mask,
        )

    # Sort all traces with finite offsets by offset for spatial reasoning
    finite_off_idx = np.flatnonzero(np.isfinite(x_arr))
    sort_order_all = finite_off_idx[np.argsort(x_arr[finite_off_idx], kind="mergesort")]
    x_all_sorted = x_arr[sort_order_all]

    # Sort valid picks by offset
    sort_order_valid = valid_idx[np.argsort(x_arr[valid_idx], kind="mergesort")]
    xv = x_arr[sort_order_valid]
    tv = t_arr[sort_order_valid]
    wv = w_arr[sort_order_valid]
    pinned_v = pinned_arr[sort_order_valid]

    # 1. Detect raw offset-time monotonicity violations (ignoring human-pinned picks)
    for k in range(1, xv.size):
        if (
            not pinned_v[k]
            and xv[k] > xv[k - 1]
            and tv[k] < tv[k - 1] - cfg.monotonicity_tolerance_s
        ):
            mono_violated[sort_order_valid[k]] = True

    # 2. Velocity-cone consensus to isolate coherent inliers (robust against >40% gross outliers)
    support = _velocity_cone_consensus(xv, tv, wv, cfg)
    max_sup = float(np.max(support))
    sup_thresh = max(cfg.min_consensus_fraction * max_sup, 0.25)
    inlier_local = (support >= sup_thresh) | pinned_v
    if int(np.sum(inlier_local)) < 3:
        top_k = np.argsort(support)[-min(3, xv.size) :]
        inlier_local = pinned_v.copy()
        inlier_local[top_k] = True

    # 3. Initial local robust reference fit on consensus inliers
    ref_sorted = _fit_local_robust_reference(
        all_offsets_sorted=x_all_sorted,
        inlier_x=xv[inlier_local],
        inlier_t=tv[inlier_local],
        inlier_w=wv[inlier_local],
        cfg=cfg,
    )
    reference_curve[sort_order_all] = ref_sorted

    # 4. Second-pass refinement excluding large-residual points from reference fit
    init_res = tv - reference_curve[sort_order_valid]
    inlier_abs_res = np.abs(init_res[inlier_local])
    mad_sigma = 1.4826 * float(np.median(inlier_abs_res)) if inlier_abs_res.size > 0 else 0.0
    res_thresh = max(cfg.outlier_residual_s, cfg.mad_multiplier * mad_sigma)

    refined_inliers = (inlier_local & (np.abs(init_res) <= res_thresh)) | pinned_v
    if int(np.sum(refined_inliers)) >= 3:
        ref_sorted = _fit_local_robust_reference(
            all_offsets_sorted=x_all_sorted,
            inlier_x=xv[refined_inliers],
            inlier_t=tv[refined_inliers],
            inlier_w=wv[refined_inliers],
            cfg=cfg,
        )
        reference_curve[sort_order_all] = ref_sorted

    # 5. Final residuals and outlier flagging
    final_res = tv - reference_curve[sort_order_valid]
    residuals[sort_order_valid] = final_res

    inlier_abs_final = (
        np.abs(final_res[refined_inliers]) if np.any(refined_inliers) else np.abs(final_res)
    )
    mad_final = 1.4826 * float(np.median(inlier_abs_final))
    final_thresh = max(cfg.outlier_residual_s, cfg.mad_multiplier * mad_final)

    is_outlier_v = (~pinned_v) & ((~inlier_local) | (np.abs(final_res) > final_thresh))
    outlier_mask[sort_order_valid[is_outlier_v]] = True

    # 6. Repair outlier picks with smooth physical reference curve & enforce monotonicity
    repaired_v = tv.copy()
    repaired_v[is_outlier_v] = reference_curve[sort_order_valid[is_outlier_v]]

    # Gentle weighted minimum-slowness isotonic projection prevents non-physical flat plateaus
    iso_weights = np.where(pinned_v, 10.0, np.where(is_outlier_v, 0.25, wv))
    monotonic_v = _weighted_isotonic_min_slowness(
        xv,
        repaired_v,
        iso_weights,
        min_slowness=1.0 / cfg.max_velocity_m_s,
    )

    for k, orig_idx in enumerate(sort_order_valid):
        if pinned_v[k]:
            filtered[orig_idx] = tv[k]
            repaired_mask[orig_idx] = False
        else:
            filtered[orig_idx] = monotonic_v[k]
            if abs(monotonic_v[k] - tv[k]) > 1e-6:
                repaired_mask[orig_idx] = True

    return PhysicsFilterResult(
        filtered_times_s=filtered,
        reference_curve_s=reference_curve,
        residuals_s=residuals,
        outlier_mask=outlier_mask,
        monotonicity_violated_mask=mono_violated,
        repaired_mask=repaired_mask,
    )
