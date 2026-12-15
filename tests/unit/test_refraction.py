"""Unit tests for 2-3 layer seismic refraction velocity-depth modeling and wave-type separation."""

from __future__ import annotations

import numpy as np
import pytest

from stratascan.io.synthetic import LayerModel, SyntheticConfig, generate_synthetic_gather
from stratascan.modeling.refraction import (
    RefractionConfig,
    estimate_vs_from_vp,
    fit_refraction_model,
    forward_refraction_traveltimes,
)
from stratascan.picking.ensemble import pick_gather_ensemble


def test_two_layer_refraction_exact_and_noisy_recovery() -> None:
    """Slope-intercept + nonlinear LS should recover 2-layer velocities and depth accurately."""
    offsets = np.arange(2.0, 50.0, 2.0, dtype=np.float64)
    true_v = (450.0, 1500.0)
    true_h = (5.0,)
    t_exact, _, _ = forward_refraction_traveltimes(offsets, true_v, true_h, trigger_delay_s=0.015)

    model = fit_refraction_model(
        offsets,
        t_exact,
        wave_type="P",
        config=RefractionConfig(n_layers="auto"),
    )
    assert model.n_layers == 2
    assert model.wave_type == "P"
    assert model.is_measured_vs is False
    assert model.is_empirical_estimate is False
    assert model.trigger_delay_s == pytest.approx(0.015, abs=1e-4)
    assert model.velocities_m_s[0] == pytest.approx(450.0, rel=0.01)
    assert model.velocities_m_s[1] == pytest.approx(1500.0, rel=0.01)
    assert model.thicknesses_m[0] == pytest.approx(5.0, rel=0.02)
    assert model.rmse_ms < 0.05
    assert model.r_squared > 0.9999

    # Add realistic ±0.5 ms pick jitter
    rng = np.random.default_rng(123)
    t_noisy = t_exact + rng.normal(0.0, 0.0004, size=t_exact.size)
    noisy_model = fit_refraction_model(
        offsets,
        t_noisy,
        wave_type="P",
        config=RefractionConfig(n_layers=2, trigger_delay_s=0.015),
    )
    assert noisy_model.velocities_m_s[0] == pytest.approx(450.0, rel=0.05)
    assert noisy_model.velocities_m_s[1] == pytest.approx(1500.0, rel=0.05)
    assert noisy_model.thicknesses_m[0] == pytest.approx(5.0, rel=0.08)


def test_three_layer_refraction_recovery_with_auto_bic_selection() -> None:
    """Auto BIC selection should identify 3 layers and recover V1, V2, V3, h1, h2 accurately."""
    offsets = np.arange(2.0, 74.0, 2.0, dtype=np.float64)
    true_v = (400.0, 1200.0, 2800.0)
    true_h = (3.5, 9.0)
    t_exact, _, _ = forward_refraction_traveltimes(offsets, true_v, true_h, trigger_delay_s=0.010)

    model = fit_refraction_model(
        offsets,
        t_exact,
        wave_type="P",
        config=RefractionConfig(n_layers="auto", trigger_delay_s=0.010),
    )
    assert model.n_layers == 3
    assert len(model.crossover_distances_m) == 2
    assert model.crossover_distances_m[0] < model.crossover_distances_m[1]
    assert model.velocities_m_s[0] == pytest.approx(400.0, rel=0.02)
    assert model.velocities_m_s[1] == pytest.approx(1200.0, rel=0.02)
    assert model.velocities_m_s[2] == pytest.approx(2800.0, rel=0.02)
    assert model.thicknesses_m[0] == pytest.approx(3.5, rel=0.03)
    assert model.thicknesses_m[1] == pytest.approx(9.0, rel=0.04)
    assert model.resolved_depth_m == pytest.approx(12.5, rel=0.03)
    assert model.time_term_delays_s.shape == offsets.shape


def test_end_to_end_synthetic_gather_to_refraction_model() -> None:
    """Hybrid picks from a noisy synthetic 2-layer gather should recover velocity-depth model."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=24,
            near_offset_m=2.0,
            receiver_spacing_m=2.0,
            layer_model=LayerModel(velocities_m_s=(450.0, 1450.0), thicknesses_m=(4.5,)),
            wavelet_type="minimum_phase",
            snr_db=16.0,
            add_mains_hum=True,
            mains_hum_ratio=0.10,
            apply_far_offset_attenuation=True,
            dead_trace_indices=(10,),
            corrupted_trace_indices=(),
            trigger_delay_s=0.015,
            seed=901,
        )
    )
    picks = pick_gather_ensemble(syn.gather)
    model = fit_refraction_model(
        syn.gather.offsets_m,
        picks.pick_times_s,
        wave_type="P",
        valid_mask=picks.valid_mask,
        config=RefractionConfig(n_layers=2, trigger_delay_s=0.015),
    )
    assert model.n_layers == 2
    assert model.velocities_m_s[0] == pytest.approx(450.0, rel=0.12)
    assert model.velocities_m_s[1] == pytest.approx(1450.0, rel=0.12)
    assert model.thicknesses_m[0] == pytest.approx(4.5, rel=0.18)


def test_strict_wave_type_separation_p_vs_sh_and_empirical_flag() -> None:
    """SPEC 5.1: P-wave must never masquerade as measured Vs; SH produces measured Vs directly."""
    offsets = np.arange(2.0, 50.0, 2.0, dtype=np.float64)
    t_sh, _, _ = forward_refraction_traveltimes(offsets, (200.0, 650.0), (6.0,))

    sh_model = fit_refraction_model(
        offsets,
        t_sh,
        wave_type="SH",
        config=RefractionConfig(n_layers=2, trigger_delay_s=0.0),
    )
    assert sh_model.wave_type == "SH"
    assert sh_model.is_measured_vs is True
    assert sh_model.is_empirical_estimate is False
    for layer in sh_model.layers:
        assert layer.vs_m_s == pytest.approx(layer.velocity_m_s)
        assert layer.vp_m_s is None
        assert layer.is_measured_vs is True
        assert layer.is_empirical_estimate is False

    t_p, _, _ = forward_refraction_traveltimes(offsets, (500.0, 1600.0), (5.0,))
    p_model = fit_refraction_model(
        offsets,
        t_p,
        wave_type="P",
        config=RefractionConfig(n_layers=2, trigger_delay_s=0.0),
    )
    assert p_model.wave_type == "P"
    assert p_model.is_measured_vs is False
    assert p_model.is_empirical_estimate is False
    assert any("horizontal layers" in w.lower() for w in p_model.warnings)
    assert any("horizontal layers" in w.lower() for w in sh_model.warnings)
    for layer in p_model.layers:
        assert layer.vp_m_s == pytest.approx(layer.velocity_m_s)
        assert layer.vs_m_s is None
        assert layer.is_measured_vs is False
        assert layer.is_empirical_estimate is False

    # Opt-in empirical conversion must set is_empirical_estimate=True and is_measured_vs=False
    emp_model = estimate_vs_from_vp(p_model, vp_vs_ratio=2.0)
    assert emp_model.is_empirical_estimate is True
    assert emp_model.is_measured_vs is False
    assert emp_model.layers[0].vs_m_s == pytest.approx(p_model.layers[0].velocity_m_s / 2.0)
    assert any("is_empirical_estimate=True" in w for w in emp_model.warnings)

    # Rejects SH model or unphysical Vp/Vs ratio
    with pytest.raises(ValueError, match="P-wave"):
        estimate_vs_from_vp(sh_model)
    with pytest.raises(ValueError, match="sqrt"):
        estimate_vs_from_vp(p_model, vp_vs_ratio=1.2)


def test_refraction_validation_errors() -> None:
    """Invalid wave types, configs, or insufficient picks should raise ValueError."""
    with pytest.raises(ValueError, match="min_points_per_layer"):
        RefractionConfig(min_points_per_layer=1)

    with pytest.raises(ValueError, match="Unsupported wave_type"):
        fit_refraction_model(
            np.array([2.0, 4.0, 6.0]),
            np.array([0.01, 0.02, 0.03]),
            wave_type="S",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="valid offset-time picks"):
        fit_refraction_model(np.array([2.0, 4.0]), np.array([0.01, 0.02]))


def test_refraction_jacobian_high_bound_and_direct_wave_zero_delay() -> None:
    """Modeler must respect max_velocity_m_s smoothly and return 0 delay on Layer 0."""
    offsets = np.arange(2.0, 62.0, 2.0, dtype=np.float64)
    true_vels = (450.0, 1400.0, 3400.0)
    true_thk = (4.0, 10.0)
    t_obs, _, _ = forward_refraction_traveltimes(offsets, true_vels, true_thk, trigger_delay_s=0.0)

    # Tight max_velocity_m_s=3500 m/s near true V3=3400 m/s exercises upper-bound parameterization
    model = fit_refraction_model(
        offsets,
        t_obs,
        wave_type="P",
        config=RefractionConfig(n_layers=3, trigger_delay_s=0.0, max_velocity_m_s=3500.0),
    )
    assert model.layers[-1].velocity_m_s <= 3500.0 + 1e-6
    assert model.layers[1].velocity_m_s >= 1.15 * model.layers[0].velocity_m_s - 1e-6
    assert model.layers[2].velocity_m_s >= 1.15 * model.layers[1].velocity_m_s - 1e-6
    assert model.rmse_ms < 0.2

    direct_mask = model.layer_assignments == 0
    assert np.any(direct_mask)
    np.testing.assert_allclose(model.time_term_delays_s[direct_mask], 0.0, atol=1e-12)


def test_forward_refraction_and_config_reject_invalid_velocities() -> None:
    """forward_refraction_traveltimes and RefractionConfig must reject invalid velocity bounds."""
    offsets = np.array([2.0, 10.0, 20.0], dtype=np.float64)
    with pytest.raises(ValueError, match="strictly increasing"):
        forward_refraction_traveltimes(offsets, (1200.0, 600.0), (5.0,))
    with pytest.raises(ValueError, match="strictly positive"):
        forward_refraction_traveltimes(offsets, (0.0, 600.0), (5.0,))
    with pytest.raises(ValueError, match="min_velocity_contrast"):
        RefractionConfig(
            min_velocity_m_s=1000.0,
            max_velocity_m_s=1100.0,
            min_velocity_contrast=1.2,
        )
    assert RefractionConfig().min_velocity_m_s == pytest.approx(55.0)
