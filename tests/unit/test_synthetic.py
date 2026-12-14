"""Unit tests for the realistic synthetic near-surface seismic gather generator."""

from __future__ import annotations

import numpy as np
import pytest

from stratascan.io.synthetic import (
    LayerModel,
    SyntheticConfig,
    compute_refraction_first_breaks,
    generate_synthetic_dataset,
    generate_synthetic_gather,
    make_minimum_phase_wavelet,
    make_ricker_wavelet,
)


def test_layer_model_validation() -> None:
    """LayerModel enforces strictly increasing positive velocities and matching thicknesses."""
    with pytest.raises(ValueError, match="at least one"):
        LayerModel(velocities_m_s=(), thicknesses_m=())

    with pytest.raises(ValueError, match="thicknesses"):
        LayerModel(velocities_m_s=(400.0, 1200.0), thicknesses_m=())

    with pytest.raises(ValueError, match="strictly positive"):
        LayerModel(velocities_m_s=(-400.0, 1200.0), thicknesses_m=(5.0,))

    with pytest.raises(ValueError, match="strictly increasing"):
        LayerModel(velocities_m_s=(1200.0, 800.0), thicknesses_m=(5.0,))


def test_compute_refraction_first_breaks_two_layer_exact() -> None:
    """2-layer refraction traveltimes should match analytical direct and head-wave formulas."""
    v1, v2, h1 = 500.0, 1500.0, 5.0
    model = LayerModel(velocities_m_s=(v1, v2), thicknesses_m=(h1,))
    offsets = np.array([2.0, 5.0, 15.0, 30.0, 50.0], dtype=np.float64)

    times, layers = compute_refraction_first_breaks(offsets, model, trigger_delay_s=0.01)

    t_intercept = (2.0 * h1 * np.sqrt(v2**2 - v1**2)) / (v1 * v2)
    # Crossover distance x_co = 2 * h1 * sqrt((v2 + v1) / (v2 - v1)) = 10 * sqrt(2) ~= 14.142 m
    expected_near = offsets[:2] / v1 + 0.01
    expected_far = offsets[2:] / v2 + t_intercept + 0.01

    np.testing.assert_allclose(times[:2], expected_near, rtol=1e-12)
    np.testing.assert_allclose(times[2:], expected_far, rtol=1e-12)
    assert list(layers) == [0, 0, 1, 1, 1]
    assert np.all(np.diff(times) > 0.0)


def test_compute_refraction_first_breaks_three_layer_crossover() -> None:
    """3-layer model should transition monotonically from layer 0 -> 1 -> 2 with offset."""
    model = LayerModel(velocities_m_s=(400.0, 1200.0, 3000.0), thicknesses_m=(3.0, 8.0))
    offsets = np.linspace(2.0, 80.0, 40)
    times, layers = compute_refraction_first_breaks(offsets, model)

    assert np.all(np.diff(times) > 0.0)
    assert set(layers.tolist()) == {0, 1, 2}
    # Layer indices must be non-decreasing with offset
    assert np.all(np.diff(layers) >= 0)


def test_wavelets_are_causal_unit_peak_and_distinct() -> None:
    """Ricker and minimum-phase wavelets should be unit-peak, causal, and physically distinct."""
    dt_s = 0.0005
    ricker = make_ricker_wavelet(dominant_freq_hz=60.0, dt_s=dt_s)
    min_phase = make_minimum_phase_wavelet(dominant_freq_hz=60.0, dt_s=dt_s)

    assert np.max(np.abs(ricker)) == pytest.approx(1.0)
    assert np.max(np.abs(min_phase)) == pytest.approx(1.0)
    assert ricker[0] == pytest.approx(0.0)
    assert np.all(np.isfinite(ricker))
    assert np.all(np.isfinite(min_phase))

    # Minimum-phase wavelet is front-loaded: peak arrives earlier than the shifted causal Ricker
    ricker_peak_idx = int(np.argmax(np.abs(ricker)))
    min_phase_peak_idx = int(np.argmax(np.abs(min_phase)))
    assert min_phase_peak_idx < ricker_peak_idx


def test_clean_signal_strictly_causal_before_first_break() -> None:
    """Clean traces must contain zero energy strictly prior to the ground-truth arrival sample."""
    for wavelet_type in ("ricker", "minimum_phase"):
        syn = generate_synthetic_gather(
            SyntheticConfig(
                n_traces=12,
                wavelet_type=wavelet_type,
                snr_db=20.0,
                add_mains_hum=False,
                dead_trace_indices=(),
                corrupted_trace_indices=(),
                seed=11,
            )
        )
        dt_s = syn.gather.dt_s
        for i in range(syn.gather.n_traces):
            onset_floor = int(np.floor(syn.first_breaks_s[i] / dt_s))
            assert onset_floor > 0
            assert np.all(syn.clean_traces[i, :onset_floor] == 0.0)
            # Energy must be present shortly after onset
            post_window = syn.clean_traces[i, onset_floor : onset_floor + 60]
            assert float(np.max(np.abs(post_window))) > 0.0


@pytest.mark.parametrize("target_snr", [2.0, 10.0, 25.0])
def test_snr_calibration_across_2_to_25_db(target_snr: float) -> None:
    """Realized SNR should match configured target across the 2-25 dB range."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=24,
            snr_db=target_snr,
            add_mains_hum=False,
            apply_far_offset_attenuation=False,
            dead_trace_indices=(),
            corrupted_trace_indices=(),
            seed=101,
        )
    )
    assert syn.target_snr_db == pytest.approx(target_snr)
    assert np.all(np.isfinite(syn.realized_snr_db))
    assert float(np.median(syn.realized_snr_db)) == pytest.approx(target_snr, abs=0.5)


def test_50hz_mains_hum_adds_narrowband_spectral_peak() -> None:
    """Enabling 50 Hz mains hum should produce a dominant narrowband peak at 50 Hz."""
    base_kwargs = dict(
        n_traces=12,
        record_length_s=0.5,  # 2 Hz frequency resolution for crisp 50 Hz bin
        sampling_rate_hz=2000.0,
        snr_db=25.0,
        apply_far_offset_attenuation=False,
        dead_trace_indices=(),
        corrupted_trace_indices=(),
        seed=55,
    )
    no_hum = generate_synthetic_gather(SyntheticConfig(add_mains_hum=False, **base_kwargs))  # type: ignore[arg-type]
    with_hum = generate_synthetic_gather(
        SyntheticConfig(add_mains_hum=True, mains_freq_hz=50.0, mains_hum_ratio=0.3, **base_kwargs)  # type: ignore[arg-type]
    )

    freqs = np.fft.rfftfreq(no_hum.gather.n_samples, d=no_hum.gather.dt_s)
    idx_50 = int(np.argmin(np.abs(freqs - 50.0)))

    power_no_hum = float(np.mean(np.abs(np.fft.rfft(no_hum.gather.traces, axis=1)[:, idx_50]) ** 2))
    power_with_hum = float(
        np.mean(np.abs(np.fft.rfft(with_hum.gather.traces, axis=1)[:, idx_50]) ** 2)
    )
    assert power_with_hum > 20.0 * power_no_hum


def test_far_offset_attenuation_reduces_amplitude_and_snr() -> None:
    """Far-offset attenuation decays clean signal amplitude and lowers far-offset SNR."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=24,
            near_offset_m=2.0,
            receiver_spacing_m=2.0,
            snr_db=15.0,
            add_mains_hum=False,
            apply_far_offset_attenuation=True,
            dead_trace_indices=(),
            corrupted_trace_indices=(),
            seed=99,
        )
    )
    clean_peaks = np.max(np.abs(syn.clean_traces), axis=1)
    assert np.all(np.diff(clean_peaks) < 0.0)
    assert clean_peaks[-1] < 0.25 * clean_peaks[0]
    assert syn.realized_snr_db[0] > syn.realized_snr_db[-1] + 10.0


def test_dead_and_corrupted_channel_injection() -> None:
    """Dead channels must be exact zeros and corrupted channels must exhibit extreme energy."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=16,
            snr_db=18.0,
            dead_trace_indices=(3, 12),
            corrupted_trace_indices=(7,),
            seed=33,
        )
    )
    assert syn.dead_trace_indices == (3, 12)
    assert syn.corrupted_trace_indices == (7,)
    assert syn.gather.dead_trace_indices == (3, 12)

    for dead_idx in (3, 12):
        assert np.all(syn.gather.traces[dead_idx] == 0.0)
        assert np.isnan(syn.realized_snr_db[dead_idx])

    assert np.isnan(syn.realized_snr_db[7])
    healthy_indices = [i for i in range(16) if i not in {3, 7, 12}]
    healthy_peaks = np.max(np.abs(syn.gather.traces[healthy_indices]), axis=1)
    median_healthy_peak = float(np.median(healthy_peaks))
    corrupted_peak = float(np.max(np.abs(syn.gather.traces[7])))
    assert corrupted_peak > 4.0 * median_healthy_peak


def test_reproducibility_with_seed() -> None:
    """Identical seeds must yield bit-exact gathers; different seeds must differ."""
    g1 = generate_synthetic_gather(SyntheticConfig(seed=777))
    g2 = generate_synthetic_gather(SyntheticConfig(seed=777))
    g3 = generate_synthetic_gather(SyntheticConfig(seed=778))

    np.testing.assert_array_equal(g1.gather.traces, g2.gather.traces)
    np.testing.assert_array_equal(g1.first_breaks_s, g2.first_breaks_s)
    assert not np.array_equal(g1.gather.traces, g3.gather.traces)


def test_generate_synthetic_dataset_covers_snr_and_wavelets() -> None:
    """Dataset helper should cover the 2-25 dB SNR span and both wavelet families."""
    dataset = generate_synthetic_dataset(n_gathers=6, snr_range_db=(2.0, 25.0), base_seed=10)
    assert len(dataset) == 6
    assert dataset[0].target_snr_db == pytest.approx(2.0)
    assert dataset[-1].target_snr_db == pytest.approx(25.0)
    assert {g.wavelet_type for g in dataset} == {"ricker", "minimum_phase"}


def test_invalid_synthetic_config_raises() -> None:
    """Invalid SyntheticConfig parameters should fail fast with ValueError."""
    with pytest.raises(ValueError, match="n_traces"):
        SyntheticConfig(n_traces=0)

    with pytest.raises(ValueError, match="Nyquist"):
        SyntheticConfig(sampling_rate_hz=200.0, dominant_freq_hz=100.0)

    with pytest.raises(ValueError, match="snr_db"):
        SyntheticConfig(snr_db=(25.0, 2.0))

    with pytest.raises(ValueError, match="record_length_s"):
        generate_synthetic_gather(
            SyntheticConfig(
                n_traces=24,
                receiver_spacing_m=5.0,
                record_length_s=0.05,
                layer_model=LayerModel(velocities_m_s=(300.0,), thicknesses_m=()),
            )
        )


def test_synthetic_ground_roll_is_causal_and_higher_amplitude() -> None:
    """Dispersive ground roll must arrive strictly after first breaks without polluting silence."""
    base_cfg = SyntheticConfig(
        n_traces=12,
        near_offset_m=2.5,
        receiver_spacing_m=4.0,
        sampling_rate_hz=2000.0,
        record_length_s=0.50,
        snr_db=25.0,
        add_mains_hum=False,
        dead_trace_indices=(),
        corrupted_trace_indices=(),
        trigger_delay_s=0.015,
        seed=314,
    )
    gr_cfg = SyntheticConfig(
        n_traces=12,
        near_offset_m=2.5,
        receiver_spacing_m=4.0,
        sampling_rate_hz=2000.0,
        record_length_s=0.50,
        snr_db=25.0,
        add_mains_hum=False,
        dead_trace_indices=(),
        corrupted_trace_indices=(),
        trigger_delay_s=0.015,
        add_ground_roll=True,
        ground_roll_velocity_m_s=180.0,
        ground_roll_freq_hz=22.0,
        ground_roll_amp_ratio=10.0,
        seed=314,
    )
    syn_clean = generate_synthetic_gather(base_cfg)
    syn_gr = generate_synthetic_gather(gr_cfg)

    np.testing.assert_allclose(syn_gr.first_breaks_s, syn_clean.first_breaks_s)
    for i in range(syn_gr.gather.n_traces):
        fb_idx = int(syn_gr.first_break_samples[i])
        # Pre-arrival samples must be identical (strict causality of ground roll)
        np.testing.assert_allclose(
            syn_gr.gather.traces[i, :fb_idx],
            syn_clean.gather.traces[i, :fb_idx],
            atol=1e-12,
        )
        # Ground roll must significantly boost peak amplitude relative to body-wave-only trace
        assert float(np.max(np.abs(syn_gr.gather.traces[i]))) > 3.0 * float(
            np.max(np.abs(syn_clean.gather.traces[i]))
        )
