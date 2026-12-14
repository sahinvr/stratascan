"""Harmonic-mean Vs30 calculator, shallow-profile extrapolation rules, and MASW interface."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stratascan.modeling.refraction import RefractionModel

ExtrapolationMethod = Literal["none", "bottom_layer_constant"]


@dataclass(frozen=True)
class VsLayer:
    """Single shear-wave velocity layer for Vs30 harmonic-mean calculation.

    Attributes:
        thickness_m: Layer thickness in meters (`None` for basal half-space).
        vs_m_s: Shear-wave velocity in m/s (> 0).
    """

    thickness_m: float | None
    vs_m_s: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.vs_m_s) or self.vs_m_s <= 0.0:
            raise ValueError(f"vs_m_s must be positive and finite, got {self.vs_m_s}.")
        if self.thickness_m is not None and (
            not np.isfinite(self.thickness_m) or self.thickness_m <= 0.0
        ):
            raise ValueError(
                f"thickness_m must be positive and finite when provided, got {self.thickness_m}."
            )


@dataclass(frozen=True)
class Vs30LayerContribution:
    """Exact contribution of one layer segment inside the top 30 meters."""

    layer_index: int
    top_depth_m: float
    bottom_depth_m: float
    thickness_used_m: float
    vs_m_s: float
    travel_time_s: float
    is_extrapolated: bool = False


@dataclass(frozen=True)
class Vs30Result:
    """Result of harmonic-mean Vs30 computation over the top 30 meters."""

    vs30_m_s: float
    target_depth_m: float
    resolved_depth_m: float
    total_travel_time_s: float
    extrapolated: bool
    extrapolated_thickness_m: float
    extrapolation_method: ExtrapolationMethod
    contributions: tuple[Vs30LayerContribution, ...]
    is_measured_vs: bool = True
    is_empirical_estimate: bool = False
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class DispersionCurve:
    """Interface contract for MASW surface-wave phase-velocity dispersion data."""

    frequencies_hz: NDArray[np.float64]
    phase_velocities_m_s: NDArray[np.float64]
    uncertainties_m_s: NDArray[np.float64] | None = None
    mode: int = 0

    def __post_init__(self) -> None:
        if self.frequencies_hz.ndim != 1 or self.phase_velocities_m_s.ndim != 1:
            raise ValueError("frequencies_hz and phase_velocities_m_s must be 1D arrays.")
        if (
            self.frequencies_hz.size != self.phase_velocities_m_s.size
            or self.frequencies_hz.size == 0
        ):
            raise ValueError("Dispersion curve arrays must be non-empty and of equal length.")
        if np.any(self.frequencies_hz <= 0.0) or np.any(self.phase_velocities_m_s <= 0.0):
            raise ValueError("Frequencies and phase velocities must be strictly positive.")
        if self.uncertainties_m_s is not None and (
            self.uncertainties_m_s.shape != self.frequencies_hz.shape
            or np.any(self.uncertainties_m_s < 0.0)
        ):
            raise ValueError("uncertainties_m_s must match shape and be non-negative.")

    @property
    def wavelengths_m(self) -> NDArray[np.float64]:
        """Apparent Rayleigh wavelengths `lambda = c(f) / f` in meters."""
        return np.asarray(self.phase_velocities_m_s / self.frequencies_hz, dtype=np.float64)

    @property
    def max_investigation_depth_m(self) -> float:
        """Rule-of-thumb MASW maximum resolved depth (`~lambda_max / 2`)."""
        return float(0.5 * np.max(self.wavelengths_m))


def compute_vs30(
    layers: Sequence[VsLayer],
    *,
    target_depth_m: float = 30.0,
    is_measured_vs: bool = True,
    is_empirical_estimate: bool = False,
) -> Vs30Result:
    """Compute exact harmonic-mean `Vs30 = 30 / sum(h_i / Vs_i)` over the top 30 meters.

    If the resolved profile is shallower than `target_depth_m` (30 m), the deepest layer's
    velocity is extrapolated constantly down to 30 m (`bottom_layer_constant`), setting
    `extrapolated=True` and recording an explicit warning.
    """
    if not layers:
        raise ValueError("At least one VsLayer is required to compute Vs30.")
    if not np.isfinite(target_depth_m) or target_depth_m <= 0.0:
        raise ValueError(f"target_depth_m must be strictly positive, got {target_depth_m}.")

    for idx, layer in enumerate(layers[:-1]):
        if layer.thickness_m is None:
            raise ValueError(
                f"Only the bottom layer may have thickness_m=None (half-space); "
                f"found None at layer index {idx}."
            )

    resolved_depth = float(
        sum(layer.thickness_m for layer in layers if layer.thickness_m is not None)
    )

    contributions: list[Vs30LayerContribution] = []
    warnings_list: list[str] = []
    current_depth = 0.0
    extrapolated = False
    extrapolated_thickness = 0.0
    extrapolation_method: ExtrapolationMethod = "none"

    for idx, layer in enumerate(layers):
        if current_depth >= target_depth_m - 1e-12:
            break

        remaining = target_depth_m - current_depth
        if layer.thickness_m is None:
            # Basal half-space extends down to target_depth_m
            h_used = remaining
            is_extrap = current_depth < target_depth_m
            if is_extrap:
                extrapolated = True
                extrapolated_thickness = h_used
                extrapolation_method = "bottom_layer_constant"
            contributions.append(
                Vs30LayerContribution(
                    layer_index=idx + 1,
                    top_depth_m=current_depth,
                    bottom_depth_m=target_depth_m,
                    thickness_used_m=h_used,
                    vs_m_s=layer.vs_m_s,
                    travel_time_s=h_used / layer.vs_m_s,
                    is_extrapolated=is_extrap,
                )
            )
            current_depth = target_depth_m
            break

        h_used = min(layer.thickness_m, remaining)
        next_depth = current_depth + h_used
        contributions.append(
            Vs30LayerContribution(
                layer_index=idx + 1,
                top_depth_m=current_depth,
                bottom_depth_m=next_depth,
                thickness_used_m=h_used,
                vs_m_s=layer.vs_m_s,
                travel_time_s=h_used / layer.vs_m_s,
                is_extrapolated=False,
            )
        )
        current_depth = next_depth

    # Finite-thickness profile shallower than target_depth_m -> constant bottom-layer extrapolation
    if current_depth < target_depth_m - 1e-12:
        bottom_vs = layers[-1].vs_m_s
        h_extrap = target_depth_m - current_depth
        extrapolated = True
        extrapolated_thickness = h_extrap
        extrapolation_method = "bottom_layer_constant"
        contributions.append(
            Vs30LayerContribution(
                layer_index=len(layers),
                top_depth_m=current_depth,
                bottom_depth_m=target_depth_m,
                thickness_used_m=h_extrap,
                vs_m_s=bottom_vs,
                travel_time_s=h_extrap / bottom_vs,
                is_extrapolated=True,
            )
        )
        current_depth = target_depth_m

    if extrapolated:
        warnings_list.append(
            f"Profile resolved depth ({resolved_depth:.2f} m) is shallower than "
            f"{target_depth_m:.1f} m; extrapolated bottom layer velocity "
            f"({layers[-1].vs_m_s:.1f} m/s) across {extrapolated_thickness:.2f} m "
            f"using constant-velocity bottom-layer extension."
        )

    if is_empirical_estimate or not is_measured_vs:
        warnings_list.append(
            "Vs30 computed from empirical Vp-derived Vs estimates (`is_empirical_estimate=True`), "
            "not direct SH-wave or MASW shear-wave measurements."
        )

    total_time_s = float(sum(c.travel_time_s for c in contributions))
    vs30 = float(target_depth_m / total_time_s)

    return Vs30Result(
        vs30_m_s=vs30,
        target_depth_m=target_depth_m,
        resolved_depth_m=resolved_depth,
        total_travel_time_s=total_time_s,
        extrapolated=extrapolated,
        extrapolated_thickness_m=extrapolated_thickness,
        extrapolation_method=extrapolation_method,
        contributions=tuple(contributions),
        is_measured_vs=is_measured_vs and not is_empirical_estimate,
        is_empirical_estimate=is_empirical_estimate,
        warnings=tuple(warnings_list),
    )


def compute_vs30_from_refraction_model(
    model: RefractionModel,
    *,
    allow_empirical_vs: bool = False,
    target_depth_m: float = 30.0,
) -> Vs30Result:
    """Compute `Vs30` from a `RefractionModel`, strictly guarding against raw P-wave misuse.

    - `wave_type="SH"` (measured `Vs`): computes directly.
    - `wave_type="P"` without empirical conversion: raises `ValueError` (never substitutes Vp).
    - `wave_type="P"` with `is_empirical_estimate=True`: requires `allow_empirical_vs=True`
      and propagates the empirical-estimate flag & warning.
    """
    if model.wave_type == "P" and not model.is_empirical_estimate:
        raise ValueError(
            "Cannot compute Vs30 directly from a P-wave (Vp) RefractionModel. "
            "Use wave_type='SH' / MASW Vs measurements, or explicitly call "
            "`estimate_vs_from_vp()` with `allow_empirical_vs=True` for preliminary estimates."
        )
    if model.is_empirical_estimate and not allow_empirical_vs:
        raise ValueError(
            "RefractionModel contains empirical Vp-derived Vs (`is_empirical_estimate=True`). "
            "Pass `allow_empirical_vs=True` explicitly to compute a preliminary Vs30 estimate."
        )

    vs_layers: list[VsLayer] = []
    for layer in model.layers:
        if layer.vs_m_s is None:
            raise ValueError(f"Layer {layer.layer_index} is missing vs_m_s.")
        vs_layers.append(VsLayer(thickness_m=layer.thickness_m, vs_m_s=layer.vs_m_s))

    return compute_vs30(
        vs_layers,
        target_depth_m=target_depth_m,
        is_measured_vs=model.is_measured_vs,
        is_empirical_estimate=model.is_empirical_estimate,
    )
