"""SH-wave +/- polarity reversal stacking (S+ - S-) / 2 to suppress P-wave leakage."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from stratascan.io.reader import SeismicGather, SeismicValidationError


@dataclass(frozen=True)
class PolarityStackResult:
    """Output of SH-wave left/right blow polarity subtraction `(S+ - S-) / 2`."""

    sh_gather: SeismicGather
    p_stack_traces: NDArray[np.float64]
    lag_samples: int
    lag_ms: float
    p_to_sh_energy_ratio_before: float
    p_suppression_db: float
    warnings: tuple[str, ...] = ()


def _estimate_global_lag(
    pos: NDArray[np.float64],
    neg: NDArray[np.float64],
    *,
    max_lag_samples: int,
) -> int:
    """Estimate integer trigger lag aligning `neg` onto `pos` via per-trace normalized NCC.

    Evaluates `|corr(pos, neg)|` on trace-normalized waveforms so that:
    - Near-offset high-amplitude traces do not dominate the correlation sum, and
    - Even when common-mode P-wave leakage exceeds SH energy (making `pos` and `neg`
      positively correlated), the lag aligns the true trigger time rather than shifting
      by half a P-wave period and amplifying P-wave leakage.
    """
    if max_lag_samples <= 0:
        return 0
    n_samples = pos.shape[1]
    if n_samples <= 2 * max_lag_samples + 4:
        return 0

    # Per-trace RMS normalization so all offsets contribute equally
    rms_p = np.sqrt(np.mean(pos * pos, axis=1, keepdims=True))
    rms_n = np.sqrt(np.mean(neg * neg, axis=1, keepdims=True))
    pos_n = np.where(rms_p > 1e-12, pos / np.maximum(rms_p, 1e-12), 0.0)
    neg_n = np.where(rms_n > 1e-12, neg / np.maximum(rms_n, 1e-12), 0.0)

    best_lag = 0
    best_abs_corr = -1.0
    for lag in range(-max_lag_samples, max_lag_samples + 1):
        if lag == 0:
            a = pos_n
            b = neg_n
        elif lag > 0:
            a = pos_n[:, lag:]
            b = neg_n[:, :-lag]
        else:
            s = -lag
            a = pos_n[:, :-s]
            b = neg_n[:, s:]
        num = float(np.sum(a * b))
        den = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
        abs_corr = abs(num / den) if den > 1e-18 else 0.0
        if abs_corr > best_abs_corr:
            best_abs_corr = abs_corr
            best_lag = lag
    return best_lag


def _shift_traces(traces: NDArray[np.float64], lag_samples: int) -> NDArray[np.float64]:
    """Shift 2D traces along time axis by integer `lag_samples` with zero padding."""
    if lag_samples == 0:
        return traces.copy()
    out = np.zeros_like(traces)
    if lag_samples > 0:
        out[:, lag_samples:] = traces[:, :-lag_samples]
    else:
        s = -lag_samples
        out[:, :-s] = traces[:, s:]
    return out


def combine_sh_polarity_gathers(
    gather_pos: SeismicGather,
    gather_neg: SeismicGather,
    *,
    align_trigger_lag: bool = True,
    max_lag_ms: float = 3.0,
    equalize_rms: bool = True,
) -> PolarityStackResult:
    """Combine opposite-polarity SH-wave blows `(S+, S-)` to cancel P-wave precursors.

    In standard shear-wave refraction acquisition, striking both ends of a weighted timber
    beam reverses SH polarity (`+SH` vs `-SH`) while preserving P-wave leakage polarity
    (`+P` vs `+P`). Computing:
    - `SH_enhanced = (S+ - S-) / 2` cancels common-mode P-wave energy and doubles SH SNR.
    - `P_stack = (S+ + S-) / 2` isolates common-mode P-wave energy for QC diagnostics.
    """
    if gather_pos.n_traces != gather_neg.n_traces:
        raise SeismicValidationError(
            f"SH polarity pair trace-count mismatch: {gather_pos.n_traces} vs "
            f"{gather_neg.n_traces}."
        )
    if abs(gather_pos.sampling_rate_hz - gather_neg.sampling_rate_hz) > 1e-3:
        raise SeismicValidationError(
            f"SH polarity pair sampling-rate mismatch: {gather_pos.sampling_rate_hz} Hz vs "
            f"{gather_neg.sampling_rate_hz} Hz."
        )
    if abs(gather_pos.start_time_s - gather_neg.start_time_s) > (0.5 / gather_pos.sampling_rate_hz):
        raise SeismicValidationError(
            f"SH polarity pair start_time_s mismatch: {gather_pos.start_time_s:.6f} s vs "
            f"{gather_neg.start_time_s:.6f} s."
        )

    n_samples = min(gather_pos.n_samples, gather_neg.n_samples)
    if n_samples < 8:
        raise SeismicValidationError("SH polarity gathers must have at least 8 samples.")

    pos = gather_pos.traces[:, :n_samples].astype(np.float64, copy=True)
    neg = gather_neg.traces[:, :n_samples].astype(np.float64, copy=True)
    warnings: list[str] = list(gather_pos.warnings)

    if gather_pos.n_samples != gather_neg.n_samples:
        warnings.append(
            f"Truncated SH polarity pair to common sample length ({n_samples} samples)."
        )

    if gather_pos.has_valid_offsets and gather_neg.has_valid_offsets:
        max_off_diff = float(np.max(np.abs(gather_pos.offsets_m - gather_neg.offsets_m)))
        if max_off_diff > 0.25:
            warnings.append(
                f"SH polarity pair offsets differ by up to {max_off_diff:.2f} m; "
                "using positive-blow receiver geometry."
            )

    if equalize_rms:
        rms_pos = float(np.sqrt(np.mean(pos * pos)))
        rms_neg = float(np.sqrt(np.mean(neg * neg)))
        if rms_pos > 1e-12 and rms_neg > 1e-12:
            neg *= rms_pos / rms_neg

    fs = gather_pos.sampling_rate_hz
    max_lag_samples = int(round(max(max_lag_ms, 0.0) * fs / 1000.0)) if align_trigger_lag else 0
    lag_samples = _estimate_global_lag(pos, neg, max_lag_samples=max_lag_samples)
    neg_aligned = _shift_traces(neg, lag_samples)

    sh_traces = 0.5 * (pos - neg_aligned)
    p_stack = 0.5 * (pos + neg_aligned)

    e_sh = float(np.sum(sh_traces * sh_traces))
    e_p = float(np.sum(p_stack * p_stack))
    p_to_sh_ratio = e_p / max(e_sh, 1e-18)
    # SH-to-P differential energy separation in dB (clamped to [-60, +60] dB)
    raw_db = 10.0 * np.log10(max(e_sh, 1e-18) / max(e_p, 1e-18))
    p_supp_db = float(np.clip(raw_db, -60.0, 60.0))

    if lag_samples != 0:
        warnings.append(
            f"Aligned SH- blow by {lag_samples} sample(s) ({lag_samples * 1000.0 / fs:.2f} ms) "
            "before polarity subtraction."
        )
    if p_to_sh_ratio > 1.5:
        warnings.append(
            "Common-mode energy exceeds differential SH energy — verify that S+ and S- files "
            "truly have opposite hammer blow polarity."
        )

    sh_gather = replace(
        gather_pos,
        traces=sh_traces,
        warnings=tuple(warnings),
    )
    return PolarityStackResult(
        sh_gather=sh_gather,
        p_stack_traces=p_stack,
        lag_samples=lag_samples,
        lag_ms=lag_samples * 1000.0 / fs,
        p_to_sh_energy_ratio_before=p_to_sh_ratio,
        p_suppression_db=p_supp_db,
        warnings=tuple(warnings),
    )


__all__ = [
    "PolarityStackResult",
    "combine_sh_polarity_gathers",
]
