"""Pure NumPy/SciPy 2-3 layer seismic refraction velocity and depth modeling.

Implements slope-intercept / crossover segmentation with nonlinear least-squares
refinement and time-term receiver delay computation.

Geophysical Integrity Rule (SPEC Section 5.1):
- `wave_type="P"` produces ONLY P-wave (`Vp`) layers (`is_measured_vs=False`).
  Empirical `Vp -> Vs` conversion is opt-in only via `estimate_vs_from_vp()` and is
  explicitly tagged with `is_empirical_estimate=True`, never presented as measured `Vs`.
- `wave_type="SH"` produces directly measured S-wave (`Vs`) layers (`is_measured_vs=True`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import optimize

WaveType = Literal["P", "SH"]
LayerCountMode = Literal["auto", 1, 2, 3]


@dataclass(frozen=True)
class VelocityLayer:
    """Single horizontal seismic velocity layer in a 1D refraction model."""

    layer_index: int
    wave_type: WaveType
    velocity_m_s: float
    thickness_m: float | None  # None denotes the basal half-space
    top_depth_m: float
    bottom_depth_m: float | None
    intercept_time_s: float
    vp_m_s: float | None = None
    vs_m_s: float | None = None
    is_measured_vs: bool = False
    is_empirical_estimate: bool = False


@dataclass(frozen=True)
class RefractionConfig:
    """Configuration for 1-3 layer slope-intercept / crossover refraction inversion."""

    n_layers: LayerCountMode = "auto"
    min_points_per_layer: int = 3
    min_velocity_contrast: float = 1.15
    min_velocity_m_s: float = 55.0
    max_velocity_m_s: float = 7000.0
    trigger_delay_s: float | None = None  # None estimates static t0 from direct wave
    bic_noise_floor_s: float = 0.0005  # 0.5 ms floor prevents overfitting discretization noise

    def __post_init__(self) -> None:
        if self.min_points_per_layer < 2:
            raise ValueError("min_points_per_layer must be >= 2.")
        if self.min_velocity_contrast <= 1.0:
            raise ValueError("min_velocity_contrast must be > 1.0.")
        if self.min_velocity_m_s <= 0.0 or self.max_velocity_m_s <= self.min_velocity_m_s:
            raise ValueError("Velocity bounds must satisfy 0 < min_velocity < max_velocity.")
        if self.max_velocity_m_s <= self.min_velocity_m_s * self.min_velocity_contrast:
            raise ValueError(
                "max_velocity_m_s must exceed min_velocity_m_s * min_velocity_contrast."
            )
        if self.trigger_delay_s is not None and self.trigger_delay_s < 0.0:
            raise ValueError("trigger_delay_s must be >= 0 when provided.")
        if self.bic_noise_floor_s <= 0.0:
            raise ValueError("bic_noise_floor_s must be strictly positive.")


@dataclass(frozen=True)
class RefractionModel:
    """Fitted 1-3 layer seismic refraction velocity-depth model."""

    wave_type: WaveType
    layers: tuple[VelocityLayer, ...]
    crossover_distances_m: tuple[float, ...]
    trigger_delay_s: float
    offsets_m: NDArray[np.float64]
    observed_times_s: NDArray[np.float64]
    predicted_times_s: NDArray[np.float64]
    layer_assignments: NDArray[np.int64]
    time_term_delays_s: NDArray[np.float64]
    rmse_ms: float
    mae_ms: float
    r_squared: float
    bic: float
    is_measured_vs: bool
    is_empirical_estimate: bool = False
    warnings: tuple[str, ...] = ()

    @property
    def n_layers(self) -> int:
        """Number of modeled layers (including basal half-space)."""
        return len(self.layers)

    @property
    def resolved_depth_m(self) -> float:
        """Total resolved depth to top of deepest refractor (0.0 for 1-layer half-space)."""
        return float(
            sum(layer.thickness_m for layer in self.layers if layer.thickness_m is not None)
        )

    @property
    def velocities_m_s(self) -> tuple[float, ...]:
        """Layer velocities from shallowest to deepest (m/s)."""
        return tuple(layer.velocity_m_s for layer in self.layers)

    @property
    def thicknesses_m(self) -> tuple[float, ...]:
        """Finite thicknesses of upper layers (m)."""
        return tuple(
            layer.thickness_m for layer in self.layers if layer.thickness_m is not None
        )


def forward_refraction_traveltimes(
    offsets_m: NDArray[np.float64],
    velocities_m_s: tuple[float, ...],
    thicknesses_m: tuple[float, ...],
    trigger_delay_s: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.int64], tuple[float, ...]]:
    """Compute exact 1-3 layer first-arrival traveltimes, layer IDs, and effective intercepts."""
    x = np.asarray(offsets_m, dtype=np.float64)
    n_layers = len(velocities_m_s)
    if n_layers == 0:
        raise ValueError("velocities_m_s must contain at least one velocity.")
    if any(not np.isfinite(v) or v <= 0.0 for v in velocities_m_s):
        raise ValueError("All layer velocities must be finite and strictly positive.")
    for i in range(1, n_layers):
        if velocities_m_s[i] <= velocities_m_s[i - 1]:
            raise ValueError(
                f"velocities_m_s must be strictly increasing, got {velocities_m_s}."
            )
    if len(thicknesses_m) != n_layers - 1:
        raise ValueError("thicknesses_m must have length len(velocities_m_s) - 1.")

    intercepts: list[float] = [0.0]
    best_t = x / velocities_m_s[0]
    best_layer = np.zeros(x.shape, dtype=np.int64)

    for k in range(1, n_layers):
        vk = velocities_m_s[k]
        ti_k = 0.0
        for j in range(k):
            vj = velocities_m_s[j]
            hj = thicknesses_m[j]
            rad = np.sqrt(vk * vk - vj * vj)
            ti_k += (2.0 * hj * rad) / (vj * vk)
        intercepts.append(ti_k)

        tk = ti_k + (x / vk)
        earlier = tk < best_t
        best_t = np.where(earlier, tk, best_t)
        best_layer = np.where(earlier, k, best_layer)

    return best_t + trigger_delay_s, best_layer, tuple(intercepts)


def _fit_line(
    x: NDArray[np.float64],
    t: NDArray[np.float64],
    *,
    fixed_intercept: float | None = None,
) -> tuple[float, float]:
    """Fit `t = intercept + slowness * x` via least squares."""
    if fixed_intercept is not None:
        denom = float(np.dot(x, x))
        if denom <= 1e-12:
            return fixed_intercept, 0.0
        slowness = float(np.dot(x, t - fixed_intercept) / denom)
        return fixed_intercept, slowness

    x_mean = float(np.mean(x))
    t_mean = float(np.mean(t))
    dx = x - x_mean
    denom = float(np.dot(dx, dx))
    if denom <= 1e-12:
        return t_mean, 0.0
    slowness = float(np.dot(dx, t - t_mean) / denom)
    intercept = t_mean - slowness * x_mean
    return intercept, slowness


def _intercepts_to_thicknesses(
    velocities: tuple[float, ...],
    eff_intercepts: tuple[float, ...],
) -> tuple[float, ...] | None:
    """Invert effective intercept times to positive layer thicknesses (m), or None if invalid."""
    n_layers = len(velocities)
    if n_layers == 1:
        return ()

    v1, v2 = velocities[0], velocities[1]
    dt2 = eff_intercepts[1]
    if v2 <= v1 or dt2 <= 0.0:
        return None
    h1 = (dt2 * v1 * v2) / (2.0 * float(np.sqrt(v2 * v2 - v1 * v1)))
    if not np.isfinite(h1) or h1 <= 0.0:
        return None

    if n_layers == 2:
        return (h1,)

    v3 = velocities[2]
    dt3 = eff_intercepts[2]
    if v3 <= v2 or dt3 <= dt2:
        return None
    layer1_delay_for_v3 = (2.0 * h1 * float(np.sqrt(v3 * v3 - v1 * v1))) / (v1 * v3)
    rem_dt3 = dt3 - layer1_delay_for_v3
    if rem_dt3 <= 0.0:
        return None
    h2 = (rem_dt3 * v2 * v3) / (2.0 * float(np.sqrt(v3 * v3 - v2 * v2)))
    if not np.isfinite(h2) or h2 <= 0.0:
        return None

    return (h1, h2)


def _refine_model_nonlinear(
    x: NDArray[np.float64],
    t: NDArray[np.float64],
    init_t0: float,
    init_velocities: tuple[float, ...],
    init_thicknesses: tuple[float, ...],
    cfg: RefractionConfig,
) -> tuple[float, tuple[float, ...], tuple[float, ...]]:
    """Refine `(t0, velocities, thicknesses)` via bounded nonlinear least squares."""
    k = len(init_velocities)
    fix_t0 = cfg.trigger_delay_s is not None
    c_min = cfg.min_velocity_contrast

    # Parameterize velocities via smooth box-constrained fractions so strict ordering
    # V_i >= c_min * V_{i-1} and V_i <= max_velocity_m_s hold without hard-clip Jacobian kinks:
    # params = [t0 (if free), v1, u2, ..., h1, ...] where u_i in [0, 1].
    p0_list: list[float] = []
    lb_list: list[float] = []
    ub_list: list[float] = []

    if not fix_t0:
        t0_ub = max(float(np.min(t)), 1e-4)
        p0_list.append(float(np.clip(init_t0, 0.0, t0_ub)))
        lb_list.append(0.0)
        ub_list.append(t0_ub)

    max_v1 = max(cfg.min_velocity_m_s * 1.01, cfg.max_velocity_m_s / (c_min ** max(k - 1, 0)))
    v1_init = float(np.clip(init_velocities[0], cfg.min_velocity_m_s, max_v1))
    p0_list.append(v1_init)
    lb_list.append(cfg.min_velocity_m_s)
    ub_list.append(max_v1)

    v_prev_init = v1_init
    for i in range(1, k):
        v_lo = v_prev_init * c_min
        v_hi = max(v_lo + 1e-6, cfg.max_velocity_m_s / (c_min ** (k - 1 - i)))
        span = max(v_hi - v_lo, 1e-6)
        u_init = float(np.clip((init_velocities[i] - v_lo) / span, 0.02, 0.98))
        p0_list.append(u_init)
        lb_list.append(0.0)
        ub_list.append(1.0)
        v_prev_init = v_lo + u_init * max(v_hi - v_lo, 0.0)

    max_h = max(float(np.max(x)) * 0.75, 5.0)
    for h in init_thicknesses:
        p0_list.append(float(np.clip(h, 0.2, max_h)))
        lb_list.append(0.1)
        ub_list.append(max_h)

    def unpack(params: NDArray[np.float64]) -> tuple[float, tuple[float, ...], tuple[float, ...]]:
        pos = 0
        if fix_t0:
            assert cfg.trigger_delay_s is not None
            t0 = cfg.trigger_delay_s
        else:
            t0 = float(params[pos])
            pos += 1
        v_list = [float(params[pos])]
        pos += 1
        for i in range(1, k):
            v_lo = v_list[-1] * c_min
            v_hi = cfg.max_velocity_m_s / (c_min ** (k - 1 - i))
            v_i = v_lo + float(params[pos]) * max(v_hi - v_lo, 0.0)
            v_list.append(v_i)
            pos += 1
        h_tuple = tuple(float(params[pos + j]) for j in range(k - 1))
        return t0, tuple(v_list), h_tuple

    def residual_fn(params: NDArray[np.float64]) -> NDArray[np.float64]:
        t0, vels, thicks = unpack(params)
        t_pred, _, _ = forward_refraction_traveltimes(x, vels, thicks, trigger_delay_s=t0)
        return t_pred - t

    res = optimize.least_squares(
        residual_fn,
        x0=np.asarray(p0_list, dtype=np.float64),
        bounds=(np.asarray(lb_list, dtype=np.float64), np.asarray(ub_list, dtype=np.float64)),
        method="trf",
        max_nfev=200,
    )
    return unpack(np.asarray(res.x, dtype=np.float64))


@dataclass(frozen=True)
class _CandidateFit:
    t0: float
    velocities: tuple[float, ...]
    thicknesses: tuple[float, ...]
    predicted_times: NDArray[np.float64]
    assignments: NDArray[np.int64]
    intercepts: tuple[float, ...]
    mse: float
    bic: float


def _evaluate_candidate(
    x: NDArray[np.float64],
    t: NDArray[np.float64],
    t0: float,
    velocities: tuple[float, ...],
    thicknesses: tuple[float, ...],
    cfg: RefractionConfig,
) -> _CandidateFit:
    """Compute forward traveltimes, MSE, and BIC for a candidate layered model."""
    t_pred, assign, intercepts = forward_refraction_traveltimes(
        x, velocities, thicknesses, trigger_delay_s=t0
    )
    resid = t_pred - t
    mse = float(np.mean(resid * resid))
    n = x.size
    n_params = (2 * len(velocities) - 1) + (0 if cfg.trigger_delay_s is not None else 1)
    eff_var = mse + (cfg.bic_noise_floor_s ** 2)
    bic = float(n * np.log(eff_var) + n_params * np.log(max(n, 2)))
    return _CandidateFit(
        t0=t0,
        velocities=velocities,
        thicknesses=thicknesses,
        predicted_times=t_pred,
        assignments=assign,
        intercepts=intercepts,
        mse=mse,
        bic=bic,
    )


def _fit_k_layers(
    x: NDArray[np.float64],
    t: NDArray[np.float64],
    k_layers: int,
    cfg: RefractionConfig,
) -> _CandidateFit | None:
    """Find best `k_layers` (1, 2, or 3) slope-intercept fit and refine with nonlinear LS."""
    n = x.size
    m = cfg.min_points_per_layer
    if n < k_layers * m:
        return None

    best_init: _CandidateFit | None = None

    if k_layers == 1:
        t0, s1 = _fit_line(x, t, fixed_intercept=cfg.trigger_delay_s)
        if s1 <= 0.0:
            return None
        v1 = float(np.clip(1.0 / s1, cfg.min_velocity_m_s, cfg.max_velocity_m_s))
        t0 = max(t0, 0.0) if cfg.trigger_delay_s is None else cfg.trigger_delay_s
        cand = _evaluate_candidate(x, t, t0, (v1,), (), cfg)
        t0_r, v_r, h_r = _refine_model_nonlinear(
            x, t, cand.t0, cand.velocities, cand.thicknesses, cfg
        )
        return _evaluate_candidate(x, t, t0_r, v_r, h_r, cfg)

    if k_layers == 2:
        for b1 in range(m, n - m + 1):
            t0, s1 = _fit_line(x[:b1], t[:b1], fixed_intercept=cfg.trigger_delay_s)
            t2, s2 = _fit_line(x[b1:], t[b1:])
            if s1 <= 0.0 or s2 <= 0.0:
                continue
            v1, v2 = 1.0 / s1, 1.0 / s2
            if not (cfg.min_velocity_m_s <= v1 < v2 <= cfg.max_velocity_m_s):
                continue
            if v2 < cfg.min_velocity_contrast * v1:
                continue
            t0_eff = max(t0, 0.0) if cfg.trigger_delay_s is None else cfg.trigger_delay_s
            thicks = _intercepts_to_thicknesses((v1, v2), (0.0, t2 - t0_eff))
            if thicks is None:
                continue
            cand = _evaluate_candidate(x, t, t0_eff, (v1, v2), thicks, cfg)
            if best_init is None or cand.mse < best_init.mse:
                best_init = cand

    elif k_layers == 3:
        for b1 in range(m, n - 2 * m + 1):
            t0, s1 = _fit_line(x[:b1], t[:b1], fixed_intercept=cfg.trigger_delay_s)
            if s1 <= 0.0:
                continue
            v1 = 1.0 / s1
            if not (cfg.min_velocity_m_s <= v1 <= cfg.max_velocity_m_s):
                continue
            t0_eff = max(t0, 0.0) if cfg.trigger_delay_s is None else cfg.trigger_delay_s

            for b2 in range(b1 + m, n - m + 1):
                t2, s2 = _fit_line(x[b1:b2], t[b1:b2])
                t3, s3 = _fit_line(x[b2:], t[b2:])
                if s2 <= 0.0 or s3 <= 0.0:
                    continue
                v2, v3 = 1.0 / s2, 1.0 / s3
                if not (v1 < v2 < v3 <= cfg.max_velocity_m_s):
                    continue
                if (
                    v2 < cfg.min_velocity_contrast * v1
                    or v3 < cfg.min_velocity_contrast * v2
                ):
                    continue
                thicks = _intercepts_to_thicknesses((v1, v2, v3), (0.0, t2 - t0_eff, t3 - t0_eff))
                if thicks is None:
                    continue
                cand = _evaluate_candidate(x, t, t0_eff, (v1, v2, v3), thicks, cfg)
                if best_init is None or cand.mse < best_init.mse:
                    best_init = cand

    if best_init is None:
        return None

    t0_r, v_r, h_r = _refine_model_nonlinear(
        x, t, best_init.t0, best_init.velocities, best_init.thicknesses, cfg
    )
    refined = _evaluate_candidate(x, t, t0_r, v_r, h_r, cfg)

    # Ensure each modeled layer actually explains at least 2 observations after refinement
    counts = [int(np.sum(refined.assignments == layer_i)) for layer_i in range(k_layers)]
    if min(counts) < 2:
        return None
    return refined


def fit_refraction_model(
    offsets_m: NDArray[np.float64],
    pick_times_s: NDArray[np.float64],
    *,
    wave_type: WaveType = "P",
    valid_mask: NDArray[np.bool_] | None = None,
    config: RefractionConfig | None = None,
) -> RefractionModel:
    """Fit a 1-3 layer seismic refraction velocity-depth model from `(offset, first_break)` picks.

    Args:
        offsets_m: Source-receiver offsets in meters.
        pick_times_s: First-arrival pick times in seconds.
        wave_type: `"P"` for P-wave refraction (outputs `Vp` only) or `"SH"` for shear-wave
            refraction (outputs directly measured `Vs`).
        valid_mask: Optional boolean mask selecting healthy/picked traces.
        config: Optional `RefractionConfig`.

    Returns:
        `RefractionModel` with strictly typed `VelocityLayer` profiles and fit diagnostics.
    """
    if wave_type not in ("P", "SH"):
        raise ValueError(f"Unsupported wave_type '{wave_type}'. Expected 'P' or 'SH'.")

    cfg = config if config is not None else RefractionConfig()
    x_raw = np.asarray(offsets_m, dtype=np.float64)
    t_raw = np.asarray(pick_times_s, dtype=np.float64)
    if x_raw.shape != t_raw.shape or x_raw.ndim != 1:
        raise ValueError("offsets_m and pick_times_s must be matching 1D arrays.")

    mask = np.isfinite(x_raw) & np.isfinite(t_raw) & (x_raw >= 0.0) & (t_raw >= 0.0)
    if valid_mask is not None:
        mask &= np.asarray(valid_mask, dtype=np.bool_)

    if int(np.sum(mask)) < max(cfg.min_points_per_layer, 3):
        raise ValueError(
            f"At least {max(cfg.min_points_per_layer, 3)} valid offset-time picks are required."
        )

    order = np.argsort(x_raw[mask], kind="mergesort")
    x = x_raw[mask][order]
    t = t_raw[mask][order]

    warnings_list: list[str] = []
    chosen: _CandidateFit | None = None

    if cfg.n_layers == "auto":
        candidates: list[_CandidateFit] = []
        for k in (1, 2, 3):
            fit_k = _fit_k_layers(x, t, k, cfg)
            if fit_k is not None:
                candidates.append(fit_k)
        if not candidates:
            raise ValueError("Unable to fit a valid physical refraction model to the given picks.")
        chosen = min(candidates, key=lambda c: c.bic)
    else:
        chosen = _fit_k_layers(x, t, int(cfg.n_layers), cfg)
        if chosen is None:
            raise ValueError(
                f"Unable to fit a physically valid {cfg.n_layers}-layer refraction model "
                "with increasing velocities and positive layer thicknesses."
            )

    # Assemble VelocityLayer tuple strictly respecting wave_type separation
    layers: list[VelocityLayer] = []
    top_depth = 0.0
    is_measured_vs = wave_type == "SH"

    for i, vel in enumerate(chosen.velocities):
        thick = chosen.thicknesses[i] if i < len(chosen.thicknesses) else None
        bottom_depth = (top_depth + thick) if thick is not None else None
        layers.append(
            VelocityLayer(
                layer_index=i + 1,
                wave_type=wave_type,
                velocity_m_s=float(vel),
                thickness_m=float(thick) if thick is not None else None,
                top_depth_m=float(top_depth),
                bottom_depth_m=float(bottom_depth) if bottom_depth is not None else None,
                intercept_time_s=float(chosen.intercepts[i]),
                vp_m_s=float(vel) if wave_type == "P" else None,
                vs_m_s=float(vel) if wave_type == "SH" else None,
                is_measured_vs=is_measured_vs,
                is_empirical_estimate=False,
            )
        )
        if bottom_depth is not None:
            top_depth = bottom_depth

    # Compute crossover distances between consecutive layers
    crossovers: list[float] = []
    for i in range(1, len(chosen.velocities)):
        v_prev = chosen.velocities[i - 1]
        v_curr = chosen.velocities[i]
        dt_i = chosen.intercepts[i] - chosen.intercepts[i - 1]
        x_co = (dt_i * v_prev * v_curr) / (v_curr - v_prev)
        crossovers.append(float(x_co))

    # 1D symmetric half-delay approximation for refracted arrivals (`assignments > 0`);
    # direct arrivals (`assignments == 0`) have zero refractor delay (`0.0`).
    # Full Gardner shot/receiver delay separation requires reciprocal shot pairs.
    assigned_vel = np.asarray(
        [chosen.velocities[int(idx)] for idx in chosen.assignments], dtype=np.float64
    )
    time_term_delays = np.where(
        chosen.assignments > 0,
        0.5 * ((t - chosen.t0) - (x / assigned_vel)),
        0.0,
    )

    residuals = chosen.predicted_times - t
    rmse_ms = float(np.sqrt(np.mean(residuals * residuals)) * 1000.0)
    mae_ms = float(np.mean(np.abs(residuals)) * 1000.0)
    ss_tot = float(np.sum((t - np.mean(t)) ** 2))
    r_squared = float(1.0 - (np.sum(residuals * residuals) / ss_tot)) if ss_tot > 1e-18 else 1.0

    warnings_list.append(
        "1D single-shot refraction assumes horizontal layers with monotonically increasing "
        "velocity with depth; dipping interfaces yield apparent velocities and low-velocity "
        "inversions (hidden layers) cannot be resolved without reciprocal/borehole data."
    )
    if wave_type == "P":
        warnings_list.append(
            "P-wave refraction yields Vp only; Vs30 requires direct SH-wave or MASW Vs data."
        )

    return RefractionModel(
        wave_type=wave_type,
        layers=tuple(layers),
        crossover_distances_m=tuple(crossovers),
        trigger_delay_s=float(chosen.t0),
        offsets_m=x,
        observed_times_s=t,
        predicted_times_s=chosen.predicted_times,
        layer_assignments=chosen.assignments,
        time_term_delays_s=time_term_delays,
        rmse_ms=rmse_ms,
        mae_ms=mae_ms,
        r_squared=r_squared,
        bic=chosen.bic,
        is_measured_vs=is_measured_vs,
        is_empirical_estimate=False,
        warnings=tuple(warnings_list),
    )


def estimate_vs_from_vp(
    model: RefractionModel,
    *,
    vp_vs_ratio: float | None = None,
    poisson_ratio: float = 0.30,
) -> RefractionModel:
    """Explicit opt-in empirical `Vp -> Vs` conversion flagged with `is_empirical_estimate=True`.

    Never presents empirical estimates as measured shear-wave velocities (`is_measured_vs=False`).
    Uses either explicit `vp_vs_ratio` (> sqrt(2)) or elastic Poisson's ratio `nu` in `[0, 0.49]`:
    `Vp / Vs = sqrt((2 - 2*nu) / (1 - 2*nu))`.
    """
    if model.wave_type != "P":
        raise ValueError("estimate_vs_from_vp() expects a P-wave ('P') RefractionModel.")

    if vp_vs_ratio is not None:
        if vp_vs_ratio <= float(np.sqrt(2.0)):
            raise ValueError("vp_vs_ratio must be > sqrt(2) (~1.414) for elastic media.")
        ratio = float(vp_vs_ratio)
        method_note = f"empirical Vp/Vs={ratio:.2f}"
    else:
        if not (0.0 <= poisson_ratio < 0.495):
            raise ValueError("poisson_ratio must lie in [0.0, 0.495).")
        ratio = float(np.sqrt((2.0 - 2.0 * poisson_ratio) / (1.0 - 2.0 * poisson_ratio)))
        method_note = f"empirical Poisson ratio nu={poisson_ratio:.2f} (Vp/Vs={ratio:.2f})"

    est_layers = tuple(
        VelocityLayer(
            layer_index=layer.layer_index,
            wave_type="P",
            velocity_m_s=layer.velocity_m_s,
            thickness_m=layer.thickness_m,
            top_depth_m=layer.top_depth_m,
            bottom_depth_m=layer.bottom_depth_m,
            intercept_time_s=layer.intercept_time_s,
            vp_m_s=layer.velocity_m_s,
            vs_m_s=float(layer.velocity_m_s / ratio),
            is_measured_vs=False,
            is_empirical_estimate=True,
        )
        for layer in model.layers
    )

    warnings_list = [
        w for w in model.warnings if "Vp only" not in w
    ]
    warnings_list.append(
        f"Vs values are NOT measured: derived via {method_note} (`is_empirical_estimate=True`). "
        "Do not use for final code-compliant TBDY 2018 classification without SH/MASW confirmation."
    )

    return RefractionModel(
        wave_type=model.wave_type,
        layers=est_layers,
        crossover_distances_m=model.crossover_distances_m,
        trigger_delay_s=model.trigger_delay_s,
        offsets_m=model.offsets_m,
        observed_times_s=model.observed_times_s,
        predicted_times_s=model.predicted_times_s,
        layer_assignments=model.layer_assignments,
        time_term_delays_s=model.time_term_delays_s,
        rmse_ms=model.rmse_ms,
        mae_ms=model.mae_ms,
        r_squared=model.r_squared,
        bic=model.bic,
        is_measured_vs=False,
        is_empirical_estimate=True,
        warnings=tuple(warnings_list),
    )
