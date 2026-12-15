"""Unit tests for seismic signal preprocessing filters and channel QC detection."""

from __future__ import annotations

import numpy as np
import pytest

from stratascan.io.synthetic import SyntheticConfig, generate_synthetic_gather
from stratascan.preprocessing.filters import (
    PreprocessingConfig,
    apply_agc,
    bandpass_filter,
    detect_faulty_channels,
    detrend_traces,
    normalize_peak,
    notch_filter,
    preprocess_gather,
)


def test_detrend_removes_dc_and_linear_drift_while_preserving_dead_traces() -> None:
    """Detrend should eliminate DC offset and linear slope without altering flat dead traces."""
    n = 400
    t = np.linspace(0.0, 1.0, n)
    sig = np.sin(2.0 * np.pi * 10.0 * t)
    with_dc_and_slope = sig + 5.0 + 3.0 * t
    traces = np.vstack([with_dc_and_slope, np.zeros(n)])

    dc_removed = detrend_traces(traces, mode="constant")
    assert abs(float(np.mean(dc_removed[0]))) < 1e-12
    assert np.all(dc_removed[1] == 0.0)

    linear_removed = detrend_traces(traces, mode="linear")
    assert abs(float(np.mean(linear_removed[0]))) < 1e-12
    assert float(np.max(np.abs(linear_removed[0] - sig))) < 0.15
    assert np.all(linear_removed[1] == 0.0)


def test_bandpass_filter_attenuates_out_of_band_and_preserves_causality() -> None:
    """Causal bandpass should pass in-band energy, reject stopband, and avoid pre-arrival leaks."""
    fs = 2000.0
    t = np.arange(1000, dtype=np.float64) / fs
    in_band = np.sin(2.0 * np.pi * 60.0 * t)
    low_freq = np.sin(2.0 * np.pi * 3.0 * t)
    high_freq = np.sin(2.0 * np.pi * 400.0 * t)

    filtered = bandpass_filter(
        in_band + low_freq + high_freq,
        sampling_rate_hz=fs,
        lowcut_hz=20.0,
        highcut_hz=150.0,
        order=4,
        zero_phase=False,
    )
    freqs = np.fft.rfftfreq(t.size, d=1.0 / fs)
    spec = np.abs(np.fft.rfft(filtered))
    p_60 = spec[int(np.argmin(np.abs(freqs - 60.0)))]
    p_3 = spec[int(np.argmin(np.abs(freqs - 3.0)))]
    p_400 = spec[int(np.argmin(np.abs(freqs - 400.0)))]
    assert p_60 > 10.0 * p_3
    assert p_60 > 10.0 * p_400

    # Strict causality: impulse at sample 200 must produce zero response before sample 200
    impulse = np.zeros(500, dtype=np.float64)
    impulse[200] = 1.0
    causal_resp = bandpass_filter(
        impulse, sampling_rate_hz=fs, lowcut_hz=15.0, highcut_hz=180.0, zero_phase=False
    )
    assert np.all(causal_resp[:200] == 0.0)
    assert float(np.max(np.abs(causal_resp[200:]))) > 0.0


def test_notch_filter_suppresses_50hz_hum() -> None:
    """Notch filter at 50 Hz should strongly suppress 50 Hz hum while preserving 90 Hz signal."""
    fs = 2000.0
    t = np.arange(1000, dtype=np.float64) / fs
    raw = np.sin(2.0 * np.pi * 50.0 * t) + np.sin(2.0 * np.pi * 90.0 * t)

    notched = notch_filter(raw, sampling_rate_hz=fs, notch_freq_hz=50.0, quality_factor=25.0)
    freqs = np.fft.rfftfreq(t.size, d=1.0 / fs)
    spec_raw = np.abs(np.fft.rfft(raw))
    spec_out = np.abs(np.fft.rfft(notched))

    idx_50 = int(np.argmin(np.abs(freqs - 50.0)))
    idx_90 = int(np.argmin(np.abs(freqs - 90.0)))
    assert spec_out[idx_50] < 0.25 * spec_raw[idx_50]
    assert spec_out[idx_90] > 0.85 * spec_raw[idx_90]


def test_peak_and_agc_normalization() -> None:
    """Peak normalization scales to unit max; AGC equalizes attenuated late arrivals."""
    fs = 2000.0
    t = np.arange(600, dtype=np.float64) / fs
    tr_loud = 10.0 * np.sin(2.0 * np.pi * 50.0 * t)
    tr_decay = np.exp(-15.0 * t) * np.sin(2.0 * np.pi * 60.0 * t)
    tr_dead = np.zeros_like(t)
    traces = np.vstack([tr_loud, tr_decay, tr_dead])

    peaked = normalize_peak(traces)
    assert float(np.max(np.abs(peaked[0]))) == pytest.approx(1.0)
    assert float(np.max(np.abs(peaked[1]))) == pytest.approx(1.0)
    assert np.all(peaked[2] == 0.0)

    agced = apply_agc(traces, sampling_rate_hz=fs, window_s=0.05)
    assert np.all(agced[2] == 0.0)
    # Late portion of decaying trace should be boosted relative to raw peak normalization
    late_raw_rms = float(np.sqrt(np.mean(peaked[1, 350:] ** 2)))
    late_agc_rms = float(np.sqrt(np.mean(agced[1, 350:] ** 2)))
    assert late_agc_rms > 5.0 * late_raw_rms


def test_detect_faulty_channels_finds_dead_and_corrupted_without_near_offset_false_positives(
) -> None:
    """Channel QC should catch dead and corrupted traces without flagging attenuated near traces."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=24,
            snr_db=12.0,
            apply_far_offset_attenuation=True,
            dead_trace_indices=(4, 19),
            corrupted_trace_indices=(9,),
            seed=2026,
        )
    )
    qc = detect_faulty_channels(syn.gather.traces)
    assert qc.dead_indices == (4, 19)
    assert qc.corrupted_indices == (9,)
    assert qc.n_valid == 21
    assert bool(qc.valid_mask[0]) is True  # Near offset must NOT be falsely flagged
    assert bool(qc.valid_mask[4]) is False
    assert bool(qc.valid_mask[9]) is False


def test_preprocess_gather_end_to_end() -> None:
    """preprocess_gather should return filtered, peak-normalized traces with QC report."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=16,
            snr_db=15.0,
            add_mains_hum=True,
            mains_hum_ratio=0.2,
            dead_trace_indices=(2,),
            corrupted_trace_indices=(10,),
            seed=19,
        )
    )
    result = preprocess_gather(syn.gather, PreprocessingConfig(normalization="peak"))
    assert result.gather.n_traces == 16
    assert result.qc.dead_indices == (2,)
    assert result.qc.corrupted_indices == (10,)
    assert np.all(result.gather.traces[2] == 0.0)
    assert float(np.max(np.abs(result.gather.traces[0]))) == pytest.approx(1.0)
    assert result.gather.dead_trace_indices == (2,)


def test_preprocessing_config_validation() -> None:
    """Invalid filter cutoff bounds or parameters should raise ValueError."""
    with pytest.raises(ValueError, match="bandpass_low_hz"):
        PreprocessingConfig(bandpass_low_hz=120.0, bandpass_high_hz=80.0)

    with pytest.raises(ValueError, match="bandpass_order"):
        PreprocessingConfig(bandpass_order=0)

    with pytest.raises(ValueError, match="agc_window_s"):
        PreprocessingConfig(agc_window_s=-0.01)

    with pytest.raises(ValueError, match="Nyquist"):
        bandpass_filter(np.ones(100), sampling_rate_hz=200.0, lowcut_hz=10.0, highcut_hz=120.0)


def test_harmonic_notch_preserves_quiet_prearrival_under_loud_ground_roll() -> None:
    """Quiet-weighted harmonic notch must NOT inject 50 Hz precursors when no mains hum exists."""
    fs = 2000.0
    n = 2000  # 1.0 s record
    t = np.arange(n, dtype=np.float64) / fs
    rng = np.random.default_rng(123)

    # Quiet pre-arrival noise (RMS ~ 0.002) followed by a huge broadband ground-roll burst at 0.3 s
    trace = rng.normal(0.0, 0.002, size=n)
    burst_env = np.exp(-0.5 * ((t - 0.35) / 0.04) ** 2)
    burst_wave = np.sin(2.0 * np.pi * 25.0 * t) + 0.4 * np.sin(2.0 * np.pi * 50.0 * t)
    trace += 10.0 * burst_env * burst_wave

    pre_rms_before = float(np.sqrt(np.mean(trace[:160] ** 2)))
    filtered = notch_filter(trace, sampling_rate_hz=fs, notch_freq_hz=50.0, method="harmonic")
    pre_rms_after = float(np.sqrt(np.mean(filtered[:160] ** 2)))

    # Pre-arrival silence must remain virtually untouched (no fake 50 Hz leakage!)
    assert pre_rms_after <= pre_rms_before * 1.15

    # Meanwhile, genuine stationary 50 Hz mains hum MUST still be strongly attenuated (>15 dB)
    hum = 0.25 * np.sin(2.0 * np.pi * 50.0 * t + 0.7)
    trace_with_hum = trace + hum
    filtered_hum = notch_filter(
        trace_with_hum, sampling_rate_hz=fs, notch_freq_hz=50.0, method="harmonic"
    )
    pre_hum_before = float(np.sqrt(np.mean(trace_with_hum[:160] ** 2)))
    pre_hum_after = float(np.sqrt(np.mean(filtered_hum[:160] ** 2)))
    attenuation_db = 20.0 * np.log10(pre_hum_before / max(pre_hum_after, 1e-12))
    assert attenuation_db >= 15.0


def test_causal_iir_notch_and_near_offset_qc_protection() -> None:
    """Causal IIR notch must stay causal and 1/r near-offset decay must not false-flag QC."""
    from stratascan.io.reader import SeismicGather
    from stratascan.preprocessing.filters import detect_faulty_channels

    # 1. Causal IIR notch: impulse at sample 200 must produce zero response before sample 200
    fs = 1000.0
    imp = np.zeros((1, 400), dtype=np.float64)
    imp[0, 200] = 1.0
    g_imp = SeismicGather(
        traces=imp,
        sampling_rate_hz=fs,
        offsets_m=np.array([5.0], dtype=np.float64),
        file_format="SYNTHETIC",
    )
    prep = preprocess_gather(
        g_imp,
        PreprocessingConfig(
            detrend_mode="none",
            notch_freq_hz=50.0,
            notch_method="iir",
            bandpass_low_hz=None,
            bandpass_high_hz=None,
            zero_phase=False,
            normalization="none",
        ),
    )
    assert np.allclose(prep.gather.traces[0, :200], 0.0, atol=1e-12)

    # 2. Near-offset 1/r smooth geometric decay must NOT trigger false corrupted_channel
    offsets = np.arange(1.0, 25.0, 2.0, dtype=np.float64)
    t = np.linspace(0.0, 0.2, 200, dtype=np.float64)
    wave = np.sin(2.0 * np.pi * 40.0 * t) * np.exp(-15.0 * t)
    # Channel 0 at 1 m is ~5x stronger than neighbors 3 m and 5 m (natural 1/r decay)
    amps = np.array([15.0, 3.8, 2.5, 2.0, 1.7, 1.5, 1.3, 1.2, 1.1, 1.0, 0.95, 0.9])
    traces = amps[:, np.newaxis] * wave[np.newaxis, :]
    qc = detect_faulty_channels(traces, offsets_m=offsets)
    assert 0 not in qc.corrupted_indices
    assert bool(qc.valid_mask[0]) is True


def test_real_field_shot10_qc_catches_unplugged_channels_and_preserves_near_trace() -> None:
    """Split-spread real-field shot10 QC must kill unplugged ch 21..23 and keep live ch 20."""
    from pathlib import Path

    from stratascan.io.reader import read_seismic_file

    shot10 = Path("data/sample/refrapy_ex2_shot10.dat")
    gather = read_seismic_file(shot10)
    prep = preprocess_gather(gather, PreprocessingConfig.for_wave_type("P"))
    assert prep.qc.dead_indices == (21, 22, 23)
    assert prep.qc.corrupted_indices == ()
    assert bool(prep.qc.valid_mask[20]) is True
    assert PreprocessingConfig.for_wave_type("SH").bandpass_low_hz == pytest.approx(8.0)
    assert PreprocessingConfig.for_wave_type("SH").zero_phase is False
