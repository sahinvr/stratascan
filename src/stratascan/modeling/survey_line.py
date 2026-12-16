"""Multi-shot SurveyLine management, reciprocal time QC, and Hagedoorn Plus-Minus inversion."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from stratascan.modeling.refraction import RefractionConfig, WaveType, fit_refraction_model


@dataclass(frozen=True)
class LineShot:
    """Single shot record along a 1D refraction survey line."""

    shot_id: str
    shot_x_m: float
    receiver_x_m: NDArray[np.float64]
    pick_times_s: NDArray[np.float64]
    valid_mask: NDArray[np.bool_] | None = None

    def active_xy(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return `(receiver_x, pick_times_s)` sorted by ascending `receiver_x` for valid picks."""
        rx = np.asarray(self.receiver_x_m, dtype=np.float64)
        tt = np.asarray(self.pick_times_s, dtype=np.float64)
        if rx.shape != tt.shape or rx.ndim != 1:
            raise ValueError("receiver_x_m and pick_times_s must be matching 1D arrays.")
        mask = np.isfinite(rx) & np.isfinite(tt) & (tt >= 0.0)
        if self.valid_mask is not None:
            mask &= np.asarray(self.valid_mask, dtype=np.bool_)
        order = np.argsort(rx[mask], kind="mergesort")
        return rx[mask][order], tt[mask][order]


@dataclass(frozen=True)
class ReciprocalPairQC:
    """Reciprocal traveltime consistency diagnostic (`t_AB` vs `t_BA`) between two shots."""

    shot_a_id: str
    shot_b_id: str
    shot_a_x_m: float
    shot_b_x_m: float
    t_ab_ms: float
    t_ba_ms: float
    diff_ms: float
    passed: bool


@dataclass(frozen=True)
class PlusMinusModel:
    """Hagedoorn Plus-Minus (GRM XY=0) dipping-refractor velocity & depth profile."""

    wave_type: WaveType
    forward_shot_id: str
    reverse_shot_id: str
    v1_m_s: float
    v2_true_m_s: float
    v2_apparent_fwd_m_s: float
    v2_apparent_rev_m_s: float
    estimated_dip_deg: float
    reciprocal_time_ms: float
    reciprocal_diff_ms: float
    geophone_x_m: NDArray[np.float64]
    depth_profile_m: NDArray[np.float64]
    t_plus_ms: NDArray[np.float64]
    t_minus_ms: NDArray[np.float64]
    warnings: tuple[str, ...] = ()


def _evaluate_traveltime_at_x(
    rx: NDArray[np.float64],
    tt: NDArray[np.float64],
    target_x: float,
    *,
    max_extrap_m: float = 6.0,
) -> float | None:
    """Evaluate traveltime at `target_x` via exact match, interpolation, or bounded extrap."""
    if rx.size < 2:
        return None
    diffs = np.abs(rx - target_x)
    nearest = int(np.argmin(diffs))
    if float(diffs[nearest]) <= 0.25:
        return float(tt[nearest])
    if float(rx[0]) <= target_x <= float(rx[-1]):
        return float(np.interp(target_x, rx, tt))
    if target_x < float(rx[0]) and (float(rx[0]) - target_x) <= max_extrap_m:
        slope = float((tt[1] - tt[0]) / max(rx[1] - rx[0], 1e-6))
        val = float(tt[0]) + slope * (target_x - float(rx[0]))
        return val if val >= 0.0 else None
    if target_x > float(rx[-1]) and (target_x - float(rx[-1])) <= max_extrap_m:
        slope = float((tt[-1] - tt[-2]) / max(rx[-1] - rx[-2], 1e-6))
        val = float(tt[-1]) + slope * (target_x - float(rx[-1]))
        return val if val >= 0.0 else None
    return None


def check_reciprocal_times(
    shots: Sequence[LineShot],
    *,
    tolerance_ms: float = 2.0,
    max_extrap_m: float = 6.0,
) -> tuple[ReciprocalPairQC, ...]:
    """Compute reciprocal traveltime QC (`|t_AB - t_BA|`) across all compatible shot pairs."""
    if len(shots) < 2:
        return ()

    active_cache = [s.active_xy() for s in shots]
    results: list[ReciprocalPairQC] = []

    for i in range(len(shots)):
        for j in range(i + 1, len(shots)):
            sa, sb = shots[i], shots[j]
            if abs(sa.shot_x_m - sb.shot_x_m) < 1.0:
                continue
            rxa, tta = active_cache[i]
            rxb, ttb = active_cache[j]
            t_ab = _evaluate_traveltime_at_x(rxa, tta, sb.shot_x_m, max_extrap_m=max_extrap_m)
            t_ba = _evaluate_traveltime_at_x(rxb, ttb, sa.shot_x_m, max_extrap_m=max_extrap_m)
            if t_ab is None or t_ba is None:
                continue
            diff_ms = abs(t_ab - t_ba) * 1000.0
            results.append(
                ReciprocalPairQC(
                    shot_a_id=sa.shot_id,
                    shot_b_id=sb.shot_id,
                    shot_a_x_m=sa.shot_x_m,
                    shot_b_x_m=sb.shot_x_m,
                    t_ab_ms=t_ab * 1000.0,
                    t_ba_ms=t_ba * 1000.0,
                    diff_ms=diff_ms,
                    passed=diff_ms <= tolerance_ms,
                )
            )
    return tuple(results)


def invert_plus_minus(
    forward_shot: LineShot,
    reverse_shot: LineShot,
    *,
    wave_type: WaveType = "P",
    v1_m_s: float | None = None,
    reciprocal_time_s: float | None = None,
    max_extrap_m: float = 6.0,
) -> PlusMinusModel:
    """Solve dipping 2-layer refractor velocity `V2_true` and depth `z(x)` via Hagedoorn Plus-Minus.

    Uses overlapping refractor arrivals between `forward_shot` (`x_A < x_B`) and `reverse_shot`
    (`x_B > x_A`):
    - Minus time: `t_minus(x) = t_fwd(x) - t_rev(x) + t_AB` -> `V2_true = 2 / (dt_minus / dx)`
    - Plus time:  `t_plus(x)  = t_fwd(x) + t_rev(x) - t_AB`
      -> `z(x) = 0.5 * t_plus * V1 * V2 / sqrt(V2^2 - V1^2)`
    """
    fwd, rev = (
        (forward_shot, reverse_shot)
        if forward_shot.shot_x_m < reverse_shot.shot_x_m
        else (reverse_shot, forward_shot)
    )
    if abs(rev.shot_x_m - fwd.shot_x_m) < 2.0:
        raise ValueError("Forward and reverse shots must be separated along the survey line.")

    rx_f, tt_f = fwd.active_xy()
    rx_r, tt_r = rev.active_xy()
    if rx_f.size < 4 or rx_r.size < 4:
        raise ValueError("At least 4 valid picks per shot are required for Plus-Minus inversion.")

    warnings: list[str] = []

    # 1. Estimate reciprocal time t_AB
    t_ab_f = _evaluate_traveltime_at_x(rx_f, tt_f, rev.shot_x_m, max_extrap_m=max_extrap_m)
    t_ab_r = _evaluate_traveltime_at_x(rx_r, tt_r, fwd.shot_x_m, max_extrap_m=max_extrap_m)
    if reciprocal_time_s is not None:
        t_ab = float(reciprocal_time_s)
        rec_diff_ms = (
            abs(t_ab_f - t_ab_r) * 1000.0
            if (t_ab_f is not None and t_ab_r is not None)
            else 0.0
        )
    elif t_ab_f is not None and t_ab_r is not None:
        t_ab = 0.5 * (t_ab_f + t_ab_r)
        rec_diff_ms = abs(t_ab_f - t_ab_r) * 1000.0
        if rec_diff_ms > 2.0:
            warnings.append(
                f"Reciprocal traveltime mismatch ({rec_diff_ms:.2f} ms > 2.0 ms) between "
                f"'{fwd.shot_id}' and '{rev.shot_id}'."
            )
    elif t_ab_f is not None or t_ab_r is not None:
        t_ab = float(t_ab_f) if t_ab_f is not None else float(t_ab_r)  # type: ignore[arg-type]
        rec_diff_ms = 0.0
        warnings.append("Only one end of the reciprocal time pair was available for t_AB.")
    else:
        raise ValueError(
            "Cannot determine reciprocal time t_AB; shots do not cover each other's positions."
        )

    # 2. Fit 2-layer 1D models on forward (rx > shot_x) & reverse (rx < shot_x) wings
    fwd_wing = rx_f > fwd.shot_x_m
    rev_wing = rx_r < rev.shot_x_m
    off_f = (
        np.abs(rx_f[fwd_wing] - fwd.shot_x_m)
        if int(np.sum(fwd_wing)) >= 4
        else np.abs(rx_f - fwd.shot_x_m)
    )
    tt_f_fit = tt_f[fwd_wing] if int(np.sum(fwd_wing)) >= 4 else tt_f
    off_r = (
        np.abs(rx_r[rev_wing] - rev.shot_x_m)
        if int(np.sum(rev_wing)) >= 4
        else np.abs(rx_r - rev.shot_x_m)
    )
    tt_r_fit = tt_r[rev_wing] if int(np.sum(rev_wing)) >= 4 else tt_r

    m_f = fit_refraction_model(
        off_f,
        tt_f_fit,
        wave_type=wave_type,
        config=RefractionConfig(n_layers=2, trigger_delay_s=0.0),
    )
    m_r = fit_refraction_model(
        off_r,
        tt_r_fit,
        wave_type=wave_type,
        config=RefractionConfig(n_layers=2, trigger_delay_s=0.0),
    )
    v1_est = (
        float(v1_m_s)
        if v1_m_s is not None
        else 0.5 * (m_f.layers[0].velocity_m_s + m_r.layers[0].velocity_m_s)
    )
    v2_app_f = float(m_f.layers[-1].velocity_m_s)
    v2_app_r = float(m_r.layers[-1].velocity_m_s)

    xc_f = float(m_f.crossover_distances_m[0]) if m_f.crossover_distances_m else 0.0
    xc_r = float(m_r.crossover_distances_m[0]) if m_r.crossover_distances_m else 0.0

    # 3. Identify overlapping geophones in the refractor zone of BOTH forward and reverse shots
    common_x: list[float] = []
    common_tf: list[float] = []
    common_tr: list[float] = []

    for x_val, tf_val in zip(rx_f, tt_f, strict=True):
        if x_val <= fwd.shot_x_m or x_val >= rev.shot_x_m:
            continue
        if (x_val - fwd.shot_x_m) < xc_f or (rev.shot_x_m - x_val) < xc_r:
            continue
        diffs_r = np.abs(rx_r - x_val)
        j = int(np.argmin(diffs_r))
        if float(diffs_r[j]) <= 0.25:
            common_x.append(float(x_val))
            common_tf.append(float(tf_val))
            common_tr.append(float(tt_r[j]))

    if len(common_x) < 3:
        raise ValueError(
            f"Only {len(common_x)} overlapping refractor geophones found between crossover "
            f"distances (xc_fwd={xc_f:.1f} m, xc_rev={xc_r:.1f} m); need >= 3 for Plus-Minus."
        )

    gx = np.asarray(common_x, dtype=np.float64)
    tf = np.asarray(common_tf, dtype=np.float64)
    tr = np.asarray(common_tr, dtype=np.float64)

    t_minus = tf - tr + t_ab
    t_plus = tf + tr - t_ab

    # Linear regression of t_minus(x) -> slope = 2*cos(theta) / V2_true
    if len(np.unique(gx)) < 2:
        raise ValueError(
            "Plus-Minus inversion requires at least 2 distinct overlapping geophone x-positions."
        )
    try:
        slope_minus = float(np.polyfit(gx, t_minus, 1)[0])
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"Degenerate geophone geometry for Plus-Minus regression: {exc}") from exc
    if slope_minus <= 1e-6:
        raise ValueError(
            "Non-positive Minus-time slope; forward/reverse refractor arrivals are inconsistent."
        )
    v2_uncorrected = float(2.0 / slope_minus)
    if v2_uncorrected <= v1_est * 1.05:
        raise ValueError(
            f"Inverted Plus-Minus V2 ({v2_uncorrected:.1f} m/s) <= V1 ({v1_est:.1f} m/s)."
        )

    # Iteratively refine planar dip: dt_minus/dx = 2*cos(theta)/V2, dz_perp/dx = sin(theta)
    cos_dip = 1.0
    v2_true = v2_uncorrected
    depths_perp = np.zeros_like(t_plus)
    dip_deg = 0.0
    for _ in range(3):
        v2_cand = v2_uncorrected * cos_dip
        if v2_cand <= v1_est * 1.02:
            break
        v2_true = float(v2_cand)
        depth_factor = (v1_est * v2_true) / math.sqrt(v2_true * v2_true - v1_est * v1_est)
        depths_perp = np.maximum(0.5 * t_plus * depth_factor, 0.0)
        try:
            dz_perp_dx = float(np.polyfit(gx, depths_perp, 1)[0])
        except np.linalg.LinAlgError:
            dz_perp_dx = 0.0
        sin_dip = float(np.clip(dz_perp_dx, -0.85, 0.85))
        dip_rad = math.asin(sin_dip)
        cos_dip = math.cos(dip_rad)
        dip_deg = float(math.degrees(dip_rad))

    depths = depths_perp / max(cos_dip, 0.25)
    if abs(dip_deg) > 10.0:
        warnings.append(
            f"Moderate-to-steep refractor dip ({dip_deg:+.1f} deg); Plus-Minus planar-dip "
            "approximation should be cross-checked with 2D traveltime tomography."
        )

    return PlusMinusModel(
        wave_type=wave_type,
        forward_shot_id=fwd.shot_id,
        reverse_shot_id=rev.shot_id,
        v1_m_s=v1_est,
        v2_true_m_s=v2_true,
        v2_apparent_fwd_m_s=v2_app_f,
        v2_apparent_rev_m_s=v2_app_r,
        estimated_dip_deg=dip_deg,
        reciprocal_time_ms=t_ab * 1000.0,
        reciprocal_diff_ms=rec_diff_ms,
        geophone_x_m=gx,
        depth_profile_m=depths,
        t_plus_ms=t_plus * 1000.0,
        t_minus_ms=t_minus * 1000.0,
        warnings=tuple(warnings),
    )


__all__ = [
    "LineShot",
    "PlusMinusModel",
    "ReciprocalPairQC",
    "check_reciprocal_times",
    "invert_plus_minus",
]
