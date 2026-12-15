"""Spectral analysis utilities: raw vs. processed FFT power spectra and single-trace STFT."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import signal


@dataclass(frozen=True)
class AverageSpectrumResult:
    """Comparison of gather-averaged FFT spectra before and after preprocessing."""

    frequencies_hz: NDArray[np.float64]
    raw_amplitude: NDArray[np.float64]
    processed_amplitude: NDArray[np.float64]
    raw_power_db: NDArray[np.float64]
    processed_power_db: NDArray[np.float64]
    dominant_freq_raw_hz: float
    dominant_freq_processed_hz: float
    n_traces_used: int


@dataclass(frozen=True)
class SpectrogramResult:
    """Single-trace Short-Time Fourier Transform (STFT) time-frequency power spectrogram."""

    times_s: NDArray[np.float64]
    frequencies_hz: NDArray[np.float64]
    power_db: NDArray[np.float64]  # Shape: (n_frequencies, n_times)
    trace_index: int
    sampling_rate_hz: float


def compute_average_fft_spectrum(
    raw_traces: NDArray[np.float64],
    processed_traces: NDArray[np.float64],
    sampling_rate_hz: float,
    *,
    valid_mask: NDArray[np.bool_] | None = None,
    max_freq_hz: float | None = None,
) -> AverageSpectrumResult:
    """Compute Tukey (alpha=0.10)-windowed gather-averaged FFT amplitude and power (dB) spectra.

    Dead/flat traces and traces excluded by `valid_mask` are omitted from the average.
    Power spectra are normalized independently to 0 dB peak so spectral shaping
    (e.g. 50 Hz notch rejection and bandpass passband) is directly comparable.
    """
    raw = np.asarray(raw_traces, dtype=np.float64)
    proc = np.asarray(processed_traces, dtype=np.float64)
    if raw.ndim != 2 or proc.ndim != 2 or raw.shape != proc.shape:
        raise ValueError(
            f"Expected matching 2D trace arrays, got {raw.shape} and {proc.shape}."
        )
    if sampling_rate_hz <= 0.0 or not np.isfinite(sampling_rate_hz):
        raise ValueError(f"sampling_rate_hz must be positive and finite, got {sampling_rate_hz}.")

    n_traces, n_samples = raw.shape
    if n_traces == 0 or n_samples < 4:
        raise ValueError("Need at least 1 trace with >= 4 samples for FFT spectrum.")

    live = (np.ptp(raw, axis=1) > 0.0) & (np.ptp(proc, axis=1) > 0.0)
    if valid_mask is not None:
        live &= np.asarray(valid_mask, dtype=np.bool_)

    selected = np.flatnonzero(live)
    if selected.size == 0:
        raise ValueError("No valid non-dead traces available to compute average FFT spectrum.")

    window = np.asarray(signal.windows.tukey(n_samples, alpha=0.10), dtype=np.float64)
    win_norm = float(np.sum(window))

    # Remove per-trace mean before Tukey (alpha=0.10) windowing so DC does not leak into low bins
    raw_sel = raw[selected] - np.mean(raw[selected], axis=1, keepdims=True)
    proc_sel = proc[selected] - np.mean(proc[selected], axis=1, keepdims=True)

    raw_fft = np.abs(np.fft.rfft(raw_sel * window[np.newaxis, :], axis=1)) / win_norm
    proc_fft = np.abs(np.fft.rfft(proc_sel * window[np.newaxis, :], axis=1)) / win_norm

    freqs = np.asarray(np.fft.rfftfreq(n_samples, d=1.0 / sampling_rate_hz), dtype=np.float64)
    raw_amp = np.mean(raw_fft, axis=0)
    proc_amp = np.mean(proc_fft, axis=0)

    if max_freq_hz is not None and max_freq_hz > 0.0:
        f_mask = freqs <= max_freq_hz
        if np.any(f_mask):
            freqs = freqs[f_mask]
            raw_amp = raw_amp[f_mask]
            proc_amp = proc_amp[f_mask]

    eps = 1e-12
    raw_ref = max(float(np.max(raw_amp)), eps)
    proc_ref = max(float(np.max(proc_amp)), eps)
    raw_db = 20.0 * np.log10(np.maximum(raw_amp / raw_ref, 1e-6))
    proc_db = 20.0 * np.log10(np.maximum(proc_amp / proc_ref, 1e-6))

    # Dominant frequency excluding exact 0 Hz DC bin when multi-bin
    start_bin = 1 if freqs.size > 1 else 0
    dom_raw = float(freqs[start_bin + int(np.argmax(raw_amp[start_bin:]))])
    dom_proc = float(freqs[start_bin + int(np.argmax(proc_amp[start_bin:]))])

    return AverageSpectrumResult(
        frequencies_hz=freqs,
        raw_amplitude=raw_amp,
        processed_amplitude=proc_amp,
        raw_power_db=raw_db,
        processed_power_db=proc_db,
        dominant_freq_raw_hz=dom_raw,
        dominant_freq_processed_hz=dom_proc,
        n_traces_used=int(selected.size),
    )


def compute_trace_spectrogram(
    trace: NDArray[np.float64],
    sampling_rate_hz: float,
    *,
    trace_index: int = 0,
    window_s: float = 0.032,
    overlap_ratio: float = 0.85,
    max_freq_hz: float | None = 250.0,
) -> SpectrogramResult:
    """Compute a single-trace STFT time-frequency power spectrogram (dB relative to peak)."""
    x = np.asarray(trace, dtype=np.float64)
    if x.ndim != 1 or x.size < 8:
        raise ValueError("Trace must be a 1D array with at least 8 samples.")
    if sampling_rate_hz <= 0.0 or not np.isfinite(sampling_rate_hz):
        raise ValueError(f"sampling_rate_hz must be positive and finite, got {sampling_rate_hz}.")
    if window_s <= 0.0 or not (0.0 <= overlap_ratio < 1.0):
        raise ValueError("window_s must be > 0 and overlap_ratio must lie in [0, 1).")

    n_samples = x.size
    nperseg = min(max(int(round(window_s * sampling_rate_hz)), 8), n_samples)
    noverlap = min(int(round(nperseg * overlap_ratio)), nperseg - 1)
    nfft = max(nperseg * 2, 128)

    freqs, times, sxx = signal.spectrogram(
        x - float(np.mean(x)),
        fs=sampling_rate_hz,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        scaling="spectrum",
        mode="psd",
    )
    freqs_arr = np.asarray(freqs, dtype=np.float64)
    times_arr = np.asarray(times, dtype=np.float64)
    sxx_arr = np.asarray(sxx, dtype=np.float64)

    if max_freq_hz is not None and max_freq_hz > 0.0:
        f_mask = freqs_arr <= max_freq_hz
        if np.any(f_mask):
            freqs_arr = freqs_arr[f_mask]
            sxx_arr = sxx_arr[f_mask, :]

    peak = float(np.max(sxx_arr))
    if peak <= 0.0:
        power_db = np.full_like(sxx_arr, -80.0, dtype=np.float64)
    else:
        power_db = 10.0 * np.log10(np.maximum(sxx_arr / peak, 1e-8))

    return SpectrogramResult(
        times_s=times_arr,
        frequencies_hz=freqs_arr,
        power_db=power_db,
        trace_index=trace_index,
        sampling_rate_hz=sampling_rate_hz,
    )
