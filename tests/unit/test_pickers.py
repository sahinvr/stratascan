"""Unit tests for classic STA/LTA and Maeda AIC first-break pickers."""

from __future__ import annotations

import numpy as np
import pytest

from stratascan.io.synthetic import SyntheticConfig, WaveletType, generate_synthetic_gather
from stratascan.picking.aic import AICConfig, compute_aic_curve, pick_gather_aic, pick_trace_aic
from stratascan.picking.sta_lta import (
    STALTAConfig,
    compute_characteristic_function,
    compute_sta_lta_curve,
    pick_gather_sta_lta,
    pick_trace_sta_lta,
)
from stratascan.preprocessing.filters import PreprocessingConfig, preprocess_gather


def test_sta_lta_and_aic_config_validation() -> None:
    """Invalid picker window and threshold parameters should raise ValueError."""
    with pytest.raises(ValueError, match="strictly less"):
        STALTAConfig(sta_window_s=0.05, lta_window_s=0.02)

    with pytest.raises(ValueError, match="trigger_threshold"):
        STALTAConfig(trigger_threshold=0.8)

    with pytest.raises(ValueError, match="search_window_s"):
        STALTAConfig(search_window_s=(0.10, 0.05))

    with pytest.raises(ValueError, match="envelope_window_s"):
        AICConfig(envelope_window_s=0.0)

    with pytest.raises(ValueError, match="search_window_s"):
        AICConfig(search_window_s=(0.2, 0.1))


def test_characteristic_functions_non_negative() -> None:
    """All STA/LTA characteristic functions must be non-negative and match trace length."""
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=200)
    for mode in ("energy", "abs", "allen"):
        cf = compute_characteristic_function(x, cf_mode=mode)  # type: ignore[arg-type]
        assert cf.shape == x.shape
        assert np.all(cf >= 0.0)


def test_dead_trace_returns_unpicked_for_both_pickers() -> None:
    """Flat zero traces must yield `(-1, nan, 0.0)` for both STA/LTA and AIC."""
    dead = np.zeros(500, dtype=np.float64)

    s_idx, s_t, s_score = pick_trace_sta_lta(dead, sampling_rate_hz=2000.0)
    assert s_idx == -1
    assert np.isnan(s_t)
    assert s_score == 0.0

    a_idx, a_t, a_score = pick_trace_aic(dead, sampling_rate_hz=2000.0)
    assert a_idx == -1
    assert np.isnan(a_t)
    assert a_score == 0.0


def test_aic_curve_minimum_aligns_with_variance_changepoint() -> None:
    """Maeda AIC curve should attain its minimum right at a clean variance step change."""
    rng = np.random.default_rng(12)
    change_idx = 120
    seg = np.concatenate(
        [
            rng.normal(0.0, 0.05, size=change_idx),
            rng.normal(0.0, 1.0, size=80),
        ]
    )
    aic = compute_aic_curve(seg, min_margin_samples=8)
    best_idx = int(np.argmin(aic))
    assert abs(best_idx - change_idx) <= 3


@pytest.mark.parametrize("wavelet_type", ["minimum_phase", "ricker"])
def test_pickers_accurate_on_high_snr_synthetic_gather(wavelet_type: WaveletType) -> None:
    """At high SNR (20 dB), both STA/LTA and AIC should recover ground truth accurately."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=20,
            wavelet_type=wavelet_type,
            dominant_freq_hz=65.0,
            snr_db=20.0,
            add_mains_hum=True,
            mains_hum_ratio=0.10,
            apply_far_offset_attenuation=False,
            dead_trace_indices=(5,),
            corrupted_trace_indices=(12,),
            seed=42,
        )
    )
    prep = preprocess_gather(syn.gather, PreprocessingConfig(notch_freq_hz=50.0))

    sta_res = pick_gather_sta_lta(prep.gather, valid_mask=prep.qc.valid_mask)
    aic_res = pick_gather_aic(prep.gather, valid_mask=prep.qc.valid_mask)

    assert sta_res.method == "sta_lta"
    assert aic_res.method == "aic"
    assert sta_res.n_traces == 20
    assert aic_res.n_traces == 20

    # Dead and corrupted traces must be skipped
    for faulty in (5, 12):
        assert bool(sta_res.valid_mask[faulty]) is False
        assert np.isnan(sta_res.pick_times_s[faulty])
        assert bool(aic_res.valid_mask[faulty]) is False
        assert np.isnan(aic_res.pick_times_s[faulty])

    healthy = prep.qc.valid_mask
    sta_err_ms = np.abs(sta_res.pick_times_s[healthy] - syn.first_breaks_s[healthy]) * 1000.0
    aic_err_ms = np.abs(aic_res.pick_times_s[healthy] - syn.first_breaks_s[healthy]) * 1000.0

    # Both classic baselines should stay tightly accurate at 20 dB SNR
    assert float(np.median(sta_err_ms)) <= 2.5
    assert float(np.median(aic_err_ms)) <= 2.5
    assert np.all((sta_res.scores[healthy] >= 0.0) & (sta_res.scores[healthy] <= 1.0))
    assert np.all((aic_res.scores[healthy] >= 0.0) & (aic_res.scores[healthy] <= 1.0))


def test_sta_lta_curve_peaks_near_onset() -> None:
    """STA/LTA ratio curve should peak near the true causal onset on a clean arrival."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=6,
            wavelet_type="minimum_phase",
            snr_db=22.0,
            add_mains_hum=False,
            apply_far_offset_attenuation=False,
            dead_trace_indices=(),
            corrupted_trace_indices=(),
            seed=9,
        )
    )
    tr = syn.gather.traces[0]
    ratio = compute_sta_lta_curve(tr, sampling_rate_hz=syn.gather.sampling_rate_hz)
    peak_time_s = int(np.argmax(ratio)) / syn.gather.sampling_rate_hz
    assert abs(peak_time_s - float(syn.first_breaks_s[0])) <= 0.003


def test_pickers_respect_explicit_search_window() -> None:
    """Explicit search_window_s should constrain picked times inside the window."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=4,
            snr_db=18.0,
            add_mains_hum=False,
            dead_trace_indices=(),
            corrupted_trace_indices=(),
            seed=5,
        )
    )
    win = (0.010, 0.080)
    sta_res = pick_gather_sta_lta(syn.gather, STALTAConfig(search_window_s=win))
    aic_res = pick_gather_aic(syn.gather, AICConfig(search_window_s=win))

    assert np.all(sta_res.pick_times_s >= win[0])
    assert np.all(sta_res.pick_times_s <= win[1])
    assert np.all(aic_res.pick_times_s >= win[0])
    assert np.all(aic_res.pick_times_s <= win[1])


def test_pickers_honor_positive_gather_start_time_s() -> None:
    """All gather pickers must offset pick_times_s by gather.start_time_s."""
    from dataclasses import replace

    from stratascan.picking.ensemble import pick_gather_ensemble

    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=8,
            snr_db=16.0,
            dead_trace_indices=(),
            corrupted_trace_indices=(),
            seed=19,
        )
    )
    shifted_gather = replace(syn.gather, start_time_s=0.050)
    sta_base = pick_gather_sta_lta(syn.gather)
    sta_shift = pick_gather_sta_lta(shifted_gather)
    aic_base = pick_gather_aic(syn.gather)
    aic_shift = pick_gather_aic(shifted_gather)
    ens_base = pick_gather_ensemble(syn.gather)
    ens_shift = pick_gather_ensemble(shifted_gather)

    np.testing.assert_allclose(sta_shift.pick_times_s, sta_base.pick_times_s + 0.050, atol=1e-6)
    np.testing.assert_allclose(aic_shift.pick_times_s, aic_base.pick_times_s + 0.050, atol=1e-6)
    np.testing.assert_allclose(ens_shift.pick_times_s, ens_base.pick_times_s + 0.050, atol=1e-6)


def test_allen_cf_is_sampling_rate_invariant() -> None:
    """Allen characteristic function peak must scale consistently from 500 Hz to 4000 Hz."""
    from stratascan.picking.sta_lta import compute_characteristic_function

    t_500 = np.arange(500, dtype=np.float64) / 500.0
    t_4000 = np.arange(4000, dtype=np.float64) / 4000.0
    sig_500 = np.sin(2.0 * np.pi * 60.0 * t_500)
    sig_4000 = np.sin(2.0 * np.pi * 60.0 * t_4000)

    cf_500 = compute_characteristic_function(sig_500, cf_mode="allen", sampling_rate_hz=500.0)
    cf_4000 = compute_characteristic_function(sig_4000, cf_mode="allen", sampling_rate_hz=4000.0)
    assert float(np.median(cf_500[10:-10])) == pytest.approx(
        float(np.median(cf_4000[80:-80])), rel=0.05
    )


def test_ensemble_supports_selectable_picker_modes() -> None:
    """EnsembleConfig must support hybrid, aic_physics, and sta_lta_physics modes."""
    from stratascan.picking.ensemble import EnsembleConfig, pick_gather_ensemble

    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=12,
            snr_db=14.0,
            dead_trace_indices=(),
            corrupted_trace_indices=(),
            seed=21,
        )
    )
    res_aic = pick_gather_ensemble(
        syn.gather, config=EnsembleConfig(wave_type="P", picker_mode="aic_physics")
    )
    res_sta = pick_gather_ensemble(
        syn.gather, config=EnsembleConfig(wave_type="P", picker_mode="sta_lta_physics")
    )
    assert res_aic.n_picked == 12
    assert res_sta.n_picked == 12
    assert np.mean(np.abs(res_aic.pick_times_s - syn.first_breaks_s)) * 1000.0 < 3.5
    assert np.mean(np.abs(res_sta.pick_times_s - syn.first_breaks_s)) * 1000.0 < 5.0
