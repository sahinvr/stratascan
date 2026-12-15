"""Signal preprocessing and channel quality-control filters for near-surface seismic gathers.

Includes:
- DC offset / linear detrending
- Causal or zero-phase Butterworth bandpass filtering
- Optional 50/60 Hz mains-hum notch filtering
- Trace amplitude normalization (peak and sliding-window AGC)
- Dead and corrupted channel detection using robust local/global statistics
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, signal

from stratascan.io.reader import SeismicGather, SeismicValidationError, TraceMetadata
from stratascan.logging import get_logger

logger = get_logger(__name__)

DetrendMode = Literal["none", "constant", "linear"]
NormalizationMode = Literal["none", "peak", "agc"]
NotchMethod = Literal["harmonic", "iir"]
WaveType = Literal["P", "SH"]


@dataclass(frozen=True)
class ChannelQCReport:
    """Per-gather channel quality-control summary."""

    dead_indices: tuple[int, ...]
    corrupted_indices: tuple[int, ...]
    valid_mask: NDArray[np.bool_]
    trace_rms: NDArray[np.float64]
    trace_peak: NDArray[np.float64]

    @property
    def n_dead(self) -> int:
        """Number of dead (flat or near-zero) channels."""
        return len(self.dead_indices)

    @property
    def n_corrupted(self) -> int:
        """Number of corrupted (excessive noise/spike/saturated) channels."""
        return len(self.corrupted_indices)

    @property
    def n_valid(self) -> int:
        """Number of healthy channels."""
        return int(np.sum(self.valid_mask))


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration for the near-surface seismic preprocessing pipeline."""

    detrend_mode: DetrendMode = "linear"

    # Optional narrowband mains power-line hum removal (e.g. 50.0 Hz + 3rd harmonic)
    notch_freq_hz: float | None = 50.0
    notch_harmonics: tuple[int, ...] = (1, 3)
    notch_method: NotchMethod = "harmonic"
    notch_quality_factor: float = 25.0

    # Configurable Butterworth bandpass filter
    bandpass_low_hz: float | None = 15.0
    bandpass_high_hz: float | None = 180.0
    bandpass_order: int = 2
    # Causal Butterworth bandpass avoids acausal ringing; Dual-Phase ML inspects both.
    zero_phase: bool = False

    # Normalization mode: "peak" preserves pre-arrival SNR; "agc" equalizes time-varying gain
    normalization: NormalizationMode = "peak"
    agc_window_s: float = 0.05

    # Channel QC thresholds
    dead_rms_ratio: float = 1e-4
    unplugged_rms_ratio: float = 0.03
    corrupted_local_rms_factor: float = 4.0
    corrupted_global_rms_factor: float = 2.5
    corrupted_local_peak_factor: float = 5.0
    local_neighbor_radius: int = 2

    @classmethod
    def for_wave_type(cls, wave_type: WaveType) -> PreprocessingConfig:
        """Return wave-type-calibrated causal preprocessing defaults for `P` or `SH`."""
        if wave_type == "SH":
            return cls(bandpass_low_hz=8.0, bandpass_high_hz=120.0, zero_phase=False)
        if wave_type == "P":
            return cls(bandpass_low_hz=15.0, bandpass_high_hz=180.0, zero_phase=False)
        raise ValueError(f"Unsupported wave_type '{wave_type}'. Expected 'P' or 'SH'.")

    def __post_init__(self) -> None:
        if self.notch_freq_hz is not None and self.notch_freq_hz <= 0.0:
            raise ValueError("notch_freq_hz must be positive when set.")
        if self.notch_quality_factor <= 0.0:
            raise ValueError("notch_quality_factor must be strictly positive.")
        if self.bandpass_low_hz is not None and self.bandpass_low_hz <= 0.0:
            raise ValueError("bandpass_low_hz must be strictly positive.")
        if self.bandpass_high_hz is not None and self.bandpass_high_hz <= 0.0:
            raise ValueError("bandpass_high_hz must be strictly positive.")
        if not (0.0 <= self.unplugged_rms_ratio < 1.0):
            raise ValueError("unplugged_rms_ratio must satisfy 0.0 <= ratio < 1.0.")
        if (
            self.bandpass_low_hz is not None
            and self.bandpass_high_hz is not None
            and self.bandpass_low_hz >= self.bandpass_high_hz
        ):
            raise ValueError("bandpass_low_hz must be strictly less than bandpass_high_hz.")
        if self.bandpass_order < 1:
            raise ValueError("bandpass_order must be >= 1.")
        if self.agc_window_s <= 0.0:
            raise ValueError("agc_window_s must be strictly positive.")
        if self.dead_rms_ratio < 0.0:
            raise ValueError("dead_rms_ratio must be >= 0.")
        if self.corrupted_local_rms_factor <= 1.0 or self.corrupted_local_peak_factor <= 1.0:
            raise ValueError("Corrupted outlier factors must be > 1.0.")
        if self.local_neighbor_radius < 1:
            raise ValueError("local_neighbor_radius must be >= 1.")


@dataclass(frozen=True)
class PreprocessedGather:
    """Output of `preprocess_gather`, pairing filtered traces with channel QC metadata."""

    gather: SeismicGather
    qc: ChannelQCReport
    config: PreprocessingConfig = field(default_factory=PreprocessingConfig)


def _ensure_2d_float64(traces: NDArray[np.float64]) -> tuple[NDArray[np.float64], bool]:
    """Validate and promote 1D trace to 2D `(1, n_samples)` for unified vectorized processing."""
    arr = np.asarray(traces, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size == 0:
            raise SeismicValidationError("Trace array cannot be empty.")
        return arr[np.newaxis, :], True
    if arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise SeismicValidationError("Traces array cannot be empty.")
        return arr, False
    raise SeismicValidationError(f"Expected 1D or 2D traces array, got shape {arr.shape}.")


def detrend_traces(
    traces: NDArray[np.float64],
    mode: DetrendMode = "linear",
) -> NDArray[np.float64]:
    """Remove DC offset (`constant`) or linear drift (`linear`) from each trace.

    Flat/dead traces remain strictly zero.
    """
    arr, was_1d = _ensure_2d_float64(traces)
    if mode == "none":
        result = arr.copy()
    elif mode == "constant":
        result = arr - np.mean(arr, axis=1, keepdims=True)
    elif mode == "linear":
        if arr.shape[1] < 2:
            result = arr - np.mean(arr, axis=1, keepdims=True)
        else:
            result = np.asarray(signal.detrend(arr, axis=1, type="linear"), dtype=np.float64)
    else:
        raise ValueError(f"Unsupported detrend mode: {mode}")

    # Preserve exact flat/dead channels as 0.0
    dead_mask = np.ptp(arr, axis=1) == 0.0
    if np.any(dead_mask):
        result[dead_mask] = 0.0

    return result[0] if was_1d else result


def notch_filter(
    traces: NDArray[np.float64],
    sampling_rate_hz: float,
    *,
    notch_freq_hz: float = 50.0,
    quality_factor: float = 25.0,
    harmonics: tuple[int, ...] = (1,),
    method: NotchMethod = "harmonic",
    zero_phase: bool = True,
) -> NDArray[np.float64]:
    """Attenuate narrowband power-line hum (e.g. 50 Hz and odd harmonics).

    `method="harmonic"` implements Butler & Russell (1993) least-squares sinusoidal
    subtraction, which achieves deep narrowband rejection on short near-surface records
    with zero startup transient and zero pre-arrival ringing. `method="iir"` applies a
    standard `scipy.signal.iirnotch` filter.
    """
    arr, was_1d = _ensure_2d_float64(traces)
    if sampling_rate_hz <= 0.0 or not np.isfinite(sampling_rate_hz):
        raise ValueError(f"sampling_rate_hz must be positive and finite, got {sampling_rate_hz}.")
    nyquist = 0.5 * sampling_rate_hz
    if notch_freq_hz <= 0.0 or notch_freq_hz >= nyquist:
        raise ValueError(
            f"notch_freq_hz ({notch_freq_hz}) must lie strictly between 0 and Nyquist ({nyquist})."
        )
    if quality_factor <= 0.0:
        raise ValueError("quality_factor must be strictly positive.")

    target_freqs = [notch_freq_hz * h for h in harmonics if 0.0 < notch_freq_hz * h < nyquist]
    if not target_freqs:
        result = arr.copy()
        return result[0] if was_1d else result

    if method == "harmonic":
        n_samples = arr.shape[1]
        duration_s = n_samples / sampling_rate_hz
        t = np.arange(n_samples, dtype=np.float64) / sampling_rate_hz
        # Flanking frequency offsets strictly outside the Dirichlet main lobe (width ~ 2/T)
        df1 = max(4.0, 2.0 / max(duration_s, 1e-6))
        df2 = max(8.0, 3.5 / max(duration_s, 1e-6))

        # Precompute cosine/sine basis vectors for each target harmonic and its flanking bands
        freq_bases: list[tuple[float, NDArray[np.float64], list[NDArray[np.float64]]]] = []
        for freq in target_freqs:
            omega_t = 2.0 * np.pi * freq * t
            target_b = np.column_stack((np.cos(omega_t), np.sin(omega_t)))
            flanks: list[NDArray[np.float64]] = []
            for f_flank in (freq - df2, freq - df1, freq + df1, freq + df2):
                if 2.0 < f_flank < nyquist - 2.0:
                    w_f = 2.0 * np.pi * f_flank * t
                    flanks.append(np.column_stack((np.cos(w_f), np.sin(w_f))))
            freq_bases.append((freq, target_b, flanks))

        filtered = arr.copy()
        for i in range(arr.shape[0]):
            trace = arr[i]
            if float(np.ptp(trace)) == 0.0:
                continue

            # Robust quiet-sample weighting: downweight transient high-amplitude seismic/ground-roll
            # bursts so stationary mains hum is estimated without leaking fake 50 Hz precursors
            # into quiet pre-arrival windows.
            centered = trace - float(np.median(trace))
            abs_c = np.abs(centered)
            mad_scale = max(1.4826 * float(np.median(abs_c)), 1e-12)
            weights = 1.0 / (1.0 + (abs_c / (3.0 * mad_scale)) ** 4)
            sqrt_w = np.sqrt(weights)
            w_trace = sqrt_w * centered

            active_cols: list[NDArray[np.float64]] = []
            for _, target_b, flanks in freq_bases:
                wb = target_b * sqrt_w[:, np.newaxis]
                coeff, _, _, _ = np.linalg.lstsq(wb, w_trace, rcond=None)
                target_power = float(np.sum(coeff * coeff))

                # Narrowband line-noise gate: subtract only if the harmonic rises clearly
                # above neighboring broadband seismic energy (prominence >= 4.0 -> +6 dB).
                if flanks:
                    flank_powers: list[float] = []
                    for fb in flanks:
                        wfb = fb * sqrt_w[:, np.newaxis]
                        fc, _, _, _ = np.linalg.lstsq(wfb, w_trace, rcond=None)
                        flank_powers.append(float(np.sum(fc * fc)))
                    ref_power = float(np.median(flank_powers))
                    if target_power < 4.0 * ref_power:
                        continue
                active_cols.append(target_b)

            if active_cols:
                design = np.hstack(active_cols)
                w_design = design * sqrt_w[:, np.newaxis]
                coeffs, _, _, _ = np.linalg.lstsq(w_design, w_trace, rcond=None)
                filtered[i] = trace - (design @ coeffs)
    elif method == "iir":
        filtered = arr.copy()
        for freq in target_freqs:
            b, a = signal.iirnotch(freq, quality_factor, fs=sampling_rate_hz)
            if zero_phase and filtered.shape[1] > 12:
                filtered = np.asarray(signal.filtfilt(b, a, filtered, axis=1), dtype=np.float64)
            else:
                zi = signal.lfilter_zi(b, a)
                out = np.empty_like(filtered)
                for i in range(filtered.shape[0]):
                    y, _ = signal.lfilter(b, a, filtered[i], zi=zi * filtered[i, 0])
                    out[i] = y
                filtered = out
    else:
        raise ValueError(f"Unsupported notch method: {method}")

    dead_mask = np.ptp(arr, axis=1) == 0.0
    if np.any(dead_mask):
        filtered[dead_mask] = 0.0

    return filtered[0] if was_1d else filtered


def bandpass_filter(
    traces: NDArray[np.float64],
    sampling_rate_hz: float,
    *,
    lowcut_hz: float | None = 15.0,
    highcut_hz: float | None = 180.0,
    order: int = 4,
    zero_phase: bool = False,
) -> NDArray[np.float64]:
    """Apply a Butterworth bandpass, highpass, or lowpass filter in SOS form.

    Uses causal filtering (`zero_phase=False`) by default so energy does not leak
    backward ahead of first-break onsets.
    """
    arr, was_1d = _ensure_2d_float64(traces)
    if sampling_rate_hz <= 0.0 or not np.isfinite(sampling_rate_hz):
        raise ValueError(f"sampling_rate_hz must be positive and finite, got {sampling_rate_hz}.")
    if order < 1:
        raise ValueError("Filter order must be >= 1.")

    if lowcut_hz is None and highcut_hz is None:
        result = arr.copy()
        return result[0] if was_1d else result

    nyquist = 0.5 * sampling_rate_hz
    if lowcut_hz is not None and (lowcut_hz <= 0.0 or lowcut_hz >= nyquist):
        raise ValueError(
            f"lowcut_hz ({lowcut_hz}) must lie strictly between 0 and Nyquist ({nyquist})."
        )
    if highcut_hz is not None and (highcut_hz <= 0.0 or highcut_hz >= nyquist):
        raise ValueError(
            f"highcut_hz ({highcut_hz}) must lie strictly between 0 and Nyquist ({nyquist})."
        )
    if lowcut_hz is not None and highcut_hz is not None and lowcut_hz >= highcut_hz:
        raise ValueError(f"lowcut_hz ({lowcut_hz}) must be < highcut_hz ({highcut_hz}).")

    if lowcut_hz is not None and highcut_hz is not None:
        sos = signal.butter(
            order,
            [lowcut_hz / nyquist, highcut_hz / nyquist],
            btype="bandpass",
            output="sos",
        )
    elif lowcut_hz is not None:
        sos = signal.butter(order, lowcut_hz / nyquist, btype="highpass", output="sos")
    else:
        assert highcut_hz is not None
        sos = signal.butter(order, highcut_hz / nyquist, btype="lowpass", output="sos")

    min_padlen = 3 * (2 * sos.shape[0] + 1)
    if zero_phase and arr.shape[1] > min_padlen:
        filtered = np.asarray(signal.sosfiltfilt(sos, arr, axis=1), dtype=np.float64)
    else:
        filtered = np.asarray(signal.sosfilt(sos, arr, axis=1), dtype=np.float64)

    dead_mask = np.ptp(arr, axis=1) == 0.0
    if np.any(dead_mask):
        filtered[dead_mask] = 0.0

    return filtered[0] if was_1d else filtered


def normalize_peak(
    traces: NDArray[np.float64],
    *,
    eps: float = 1e-12,
) -> NDArray[np.float64]:
    """Scale each live trace by its maximum absolute amplitude into `[-1, 1]`."""
    arr, was_1d = _ensure_2d_float64(traces)
    peaks = np.max(np.abs(arr), axis=1, keepdims=True)
    result = np.zeros_like(arr, dtype=np.float64)
    live = peaks[:, 0] > eps
    if np.any(live):
        result[live] = arr[live] / peaks[live]
    return result[0] if was_1d else result


def apply_agc(
    traces: NDArray[np.float64],
    sampling_rate_hz: float,
    *,
    window_s: float = 0.05,
    eps: float = 1e-12,
) -> NDArray[np.float64]:
    """Apply sliding-window RMS Automatic Gain Control (AGC) to each trace."""
    arr, was_1d = _ensure_2d_float64(traces)
    if sampling_rate_hz <= 0.0 or not np.isfinite(sampling_rate_hz):
        raise ValueError(f"sampling_rate_hz must be positive and finite, got {sampling_rate_hz}.")
    if window_s <= 0.0:
        raise ValueError("window_s must be strictly positive.")

    win_samples = max(int(round(window_s * sampling_rate_hz)), 3)
    if win_samples % 2 == 0:
        win_samples += 1
    win_samples = min(win_samples, arr.shape[1])

    result = np.zeros_like(arr, dtype=np.float64)
    for i in range(arr.shape[0]):
        tr = arr[i]
        if float(np.ptp(tr)) == 0.0:
            continue
        sq = tr * tr
        local_power = ndimage.uniform_filter1d(sq, size=win_samples, mode="nearest")
        local_rms = np.sqrt(np.maximum(local_power, 0.0))
        trace_rms = float(np.sqrt(np.mean(sq)))
        floor = max(eps, 1e-3 * trace_rms)
        scaled = tr / (local_rms + floor)
        peak = float(np.max(np.abs(scaled)))
        result[i] = scaled / peak if peak > eps else 0.0

    return result[0] if was_1d else result


def _flag_corrupted_branch(
    branch_indices: list[int],
    *,
    has_valid_offsets: bool,
    trace_rms: NDArray[np.float64],
    trace_peak: NDArray[np.float64],
    trace_crest: NDArray[np.float64],
    live_global_med_rms: float,
    corrupted_local_rms_factor: float,
    corrupted_global_rms_factor: float,
    corrupted_local_peak_factor: float,
    local_neighbor_radius: int,
) -> set[int]:
    """Run local/global corrupted-trace checks on a single ordered spread branch."""
    flagged: set[int] = set()
    if len(branch_indices) < 3:
        return flagged

    for pos, idx in enumerate(branch_indices):
        lo = max(0, pos - local_neighbor_radius)
        hi = min(len(branch_indices), pos + local_neighbor_radius + 1)
        neighbors = [branch_indices[j] for j in range(lo, hi) if j != pos]
        if not neighbors:
            continue

        local_med_rms = float(np.median(trace_rms[neighbors]))
        local_med_peak = float(np.median(trace_peak[neighbors]))
        local_med_crest = float(np.median(trace_crest[neighbors]))

        is_rms_outlier = (
            local_med_rms > 0.0
            and trace_rms[idx] > corrupted_local_rms_factor * local_med_rms
            and trace_rms[idx] > corrupted_global_rms_factor * live_global_med_rms
        )
        is_peak_outlier = (
            local_med_peak > 0.0
            and trace_peak[idx] > corrupted_local_peak_factor * local_med_peak
            and trace_rms[idx] > 1.5 * local_med_rms
        )

        # Guard nearest-offset receiver on this branch against 1/r geometric decay
        if pos == 0 and has_valid_offsets and (is_rms_outlier or is_peak_outlier):
            next1, next2 = branch_indices[1], branch_indices[2]
            smooth_decay = trace_rms[idx] > trace_rms[next1] >= trace_rms[next2]
            spike_crest_anomaly = trace_crest[idx] > 1.6 * max(local_med_crest, 1.0)
            extreme_rms = (
                local_med_rms > 0.0
                and trace_rms[idx] > 1.5 * corrupted_local_rms_factor * local_med_rms
            )
            if smooth_decay and not spike_crest_anomaly and not extreme_rms:
                continue

        if is_rms_outlier or is_peak_outlier:
            flagged.add(idx)

    return flagged


def detect_faulty_channels(
    traces: NDArray[np.float64],
    *,
    offsets_m: NDArray[np.float64] | None = None,
    signed_offsets_m: NDArray[np.float64] | None = None,
    dead_rms_ratio: float = 1e-4,
    unplugged_rms_ratio: float = 0.03,
    corrupted_local_rms_factor: float = 4.0,
    corrupted_global_rms_factor: float = 2.5,
    corrupted_local_peak_factor: float = 5.0,
    local_neighbor_radius: int = 2,
) -> ChannelQCReport:
    """Detect dead (flat/unplugged) and corrupted (spike/loud-noise/clipped) channels.

    Flags flat/zero traces (`dead_rms_ratio`) as well as unplugged ADC noise-floor traces
    (`unplugged_rms_ratio` relative to spread median RMS), then checks corrupted traces per
    signed spread branch so symmetric or split-spread geometries do not break the 1/r
    near-offset geometric spreading guard.
    """
    arr, _ = _ensure_2d_float64(traces)
    n_traces = arr.shape[0]

    # Detrend DC offset before amplitude metrics so a constant offset doesn't mask a dead trace
    centered = arr - np.mean(arr, axis=1, keepdims=True)
    trace_rms = np.sqrt(np.mean(centered * centered, axis=1))
    trace_peak = np.max(np.abs(centered), axis=1)
    trace_ptp = np.ptp(arr, axis=1)
    trace_crest = trace_peak / np.maximum(trace_rms, 1e-12)

    nonzero_rms = trace_rms[trace_ptp > 0.0]
    global_med_rms = float(np.median(nonzero_rms)) if nonzero_rms.size > 0 else 0.0
    dead_threshold_ratio = max(dead_rms_ratio, unplugged_rms_ratio)

    dead_set: set[int] = set()
    for i in range(n_traces):
        if trace_ptp[i] == 0.0 or (
            global_med_rms > 0.0 and trace_rms[i] <= dead_threshold_ratio * global_med_rms
        ):
            dead_set.add(i)

    live_indices = [i for i in range(n_traces) if i not in dead_set]
    has_valid_offsets = (
        offsets_m is not None
        and offsets_m.shape == (n_traces,)
        and bool(np.all(np.isfinite(offsets_m[live_indices])))
        and len(live_indices) > 1
    )
    has_signed_offsets = (
        signed_offsets_m is not None
        and signed_offsets_m.shape == (n_traces,)
        and bool(np.all(np.isfinite(signed_offsets_m[live_indices])))
        and len(live_indices) > 1
    )

    corrupted_set: set[int] = set()
    if len(live_indices) >= 3:
        live_global_med_rms = float(np.median(trace_rms[live_indices]))

        branches: list[list[int]] = []
        if has_signed_offsets and signed_offsets_m is not None:
            neg = [i for i in live_indices if float(signed_offsets_m[i]) < 0.0]
            pos_side = [i for i in live_indices if float(signed_offsets_m[i]) >= 0.0]
            if neg and pos_side:
                branches.append(sorted(neg, key=lambda idx: abs(float(signed_offsets_m[idx]))))
                branches.append(
                    sorted(pos_side, key=lambda idx: abs(float(signed_offsets_m[idx])))
                )
            else:
                branches.append(
                    sorted(live_indices, key=lambda idx: abs(float(signed_offsets_m[idx])))
                )
        elif has_valid_offsets and offsets_m is not None:
            branches.append(sorted(live_indices, key=lambda idx: float(offsets_m[idx])))
        else:
            branches.append(live_indices)

        for branch in branches:
            corrupted_set.update(
                _flag_corrupted_branch(
                    branch,
                    has_valid_offsets=has_valid_offsets or has_signed_offsets,
                    trace_rms=trace_rms,
                    trace_peak=trace_peak,
                    trace_crest=trace_crest,
                    live_global_med_rms=live_global_med_rms,
                    corrupted_local_rms_factor=corrupted_local_rms_factor,
                    corrupted_global_rms_factor=corrupted_global_rms_factor,
                    corrupted_local_peak_factor=corrupted_local_peak_factor,
                    local_neighbor_radius=local_neighbor_radius,
                )
            )

    valid_mask = np.ones(n_traces, dtype=np.bool_)
    for idx in dead_set | corrupted_set:
        valid_mask[idx] = False

    return ChannelQCReport(
        dead_indices=tuple(sorted(dead_set)),
        corrupted_indices=tuple(sorted(corrupted_set)),
        valid_mask=valid_mask,
        trace_rms=trace_rms,
        trace_peak=trace_peak,
    )


def preprocess_gather(
    gather: SeismicGather,
    config: PreprocessingConfig | None = None,
) -> PreprocessedGather:
    """Run channel QC, detrending, optional notch/bandpass filtering, and normalization."""
    cfg = config if config is not None else PreprocessingConfig()

    signed_offsets: NDArray[np.float64] | None = None
    if len(gather.trace_metadata) == gather.n_traces:
        coords = [
            float(m.receiver_x_m - m.source_x_m)
            if (m.receiver_x_m is not None and m.source_x_m is not None)
            else float("nan")
            for m in gather.trace_metadata
        ]
        cand = np.asarray(coords, dtype=np.float64)
        if np.all(np.isfinite(cand)):
            signed_offsets = cand

    qc = detect_faulty_channels(
        gather.traces,
        offsets_m=gather.offsets_m,
        signed_offsets_m=signed_offsets,
        dead_rms_ratio=cfg.dead_rms_ratio,
        unplugged_rms_ratio=cfg.unplugged_rms_ratio,
        corrupted_local_rms_factor=cfg.corrupted_local_rms_factor,
        corrupted_global_rms_factor=cfg.corrupted_global_rms_factor,
        corrupted_local_peak_factor=cfg.corrupted_local_peak_factor,
        local_neighbor_radius=cfg.local_neighbor_radius,
    )

    data = detrend_traces(gather.traces, mode=cfg.detrend_mode)

    nyquist = 0.5 * gather.sampling_rate_hz
    if cfg.notch_freq_hz is not None and cfg.notch_freq_hz < nyquist:
        data = notch_filter(
            data,
            sampling_rate_hz=gather.sampling_rate_hz,
            notch_freq_hz=cfg.notch_freq_hz,
            quality_factor=cfg.notch_quality_factor,
            harmonics=cfg.notch_harmonics,
            method=cfg.notch_method,
            zero_phase=cfg.zero_phase,
        )

    if cfg.bandpass_low_hz is not None or cfg.bandpass_high_hz is not None:
        high_hz = cfg.bandpass_high_hz
        if high_hz is not None and high_hz >= nyquist:
            high_hz = 0.9 * nyquist
        low_hz = cfg.bandpass_low_hz
        if low_hz is not None and high_hz is not None and low_hz >= high_hz:
            low_hz = None
        data = bandpass_filter(
            data,
            sampling_rate_hz=gather.sampling_rate_hz,
            lowcut_hz=low_hz,
            highcut_hz=high_hz,
            order=cfg.bandpass_order,
            zero_phase=cfg.zero_phase,
        )

    if cfg.normalization == "peak":
        data = normalize_peak(data)
    elif cfg.normalization == "agc":
        data = apply_agc(data, sampling_rate_hz=gather.sampling_rate_hz, window_s=cfg.agc_window_s)

    # Zero out dead channels so filter transients cannot resurrect them
    for dead_idx in qc.dead_indices:
        data[dead_idx] = 0.0

    dead_set = set(qc.dead_indices)
    if gather.trace_metadata:
        updated_meta = tuple(
            replace(meta, is_dead=(meta.channel_index in dead_set))
            for meta in gather.trace_metadata
        )
    else:
        updated_meta = tuple(
            TraceMetadata(
                channel_index=i,
                channel_number=i + 1,
                offset_m=float(gather.offsets_m[i]) if np.isfinite(gather.offsets_m[i]) else None,
                is_dead=(i in dead_set),
            )
            for i in range(gather.n_traces)
        )

    warnings_list = list(gather.warnings)
    if qc.corrupted_indices:
        warnings_list.append(
            f"QC flagged {qc.n_corrupted} corrupted trace(s) at indices: "
            f"{list(qc.corrupted_indices)}."
        )

    processed = SeismicGather(
        traces=data,
        sampling_rate_hz=gather.sampling_rate_hz,
        offsets_m=gather.offsets_m.copy(),
        file_format=gather.file_format,
        source_path=gather.source_path,
        start_time_s=gather.start_time_s,
        trace_metadata=updated_meta,
        warnings=tuple(warnings_list),
    )

    logger.debug(
        "seismic_gather_preprocessed",
        n_traces=processed.n_traces,
        n_valid=qc.n_valid,
        n_dead=qc.n_dead,
        n_corrupted=qc.n_corrupted,
        normalization=cfg.normalization,
    )

    return PreprocessedGather(gather=processed, qc=qc, config=cfg)
