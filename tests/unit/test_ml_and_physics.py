"""Unit tests for dual-phase ML features, LightGBM picker, physics filter, and hybrid ensemble."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stratascan.io.reader import read_seismic_file
from stratascan.io.synthetic import (
    LayerModel,
    SyntheticConfig,
    WaveletType,
    generate_synthetic_gather,
)
from stratascan.picking.ensemble import (
    EnsembleConfig,
    estimate_local_snr_db,
    pick_gather_ensemble,
)
from stratascan.picking.features import (
    FEATURE_NAMES,
    N_FEATURES,
    extract_trace_features,
    preprocess_dual_phase,
)
from stratascan.picking.ml_picker import (
    DEFAULT_MODEL_FILENAME,
    DEFAULT_MODEL_PATH,
    MAX_MODEL_SIZE_BYTES,
    LightGBMFirstBreakPicker,
    MLPickerConfig,
    TrainingConfig,
    resolve_model_path,
)
from stratascan.picking.physics_filter import (
    PhysicsFilterConfig,
    filter_picks_physics,
)

SAMPLE_SEGY_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "sample" / "sample_refraction_24ch.sgy"
)


def test_extract_trace_features_shape_finiteness_and_scale_invariance() -> None:
    """Dual-phase feature matrix must have fixed shape, finite values, and gain invariance."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=4,
            snr_db=15.0,
            dead_trace_indices=(2,),
            corrupted_trace_indices=(),
            seed=301,
        )
    )
    prep_c, prep_z = preprocess_dual_phase(syn.gather)
    fs = syn.gather.sampling_rate_hz

    feats = extract_trace_features(prep_c.gather.traces[0], prep_z.gather.traces[0], fs)
    assert feats.shape == (syn.gather.n_samples, N_FEATURES)
    assert len(FEATURE_NAMES) == N_FEATURES
    assert np.all(np.isfinite(feats))

    # Scaling both traces by 100x must preserve scale-invariant features closely
    feats_scaled = extract_trace_features(
        100.0 * prep_c.gather.traces[0], 100.0 * prep_z.gather.traces[0], fs
    )
    np.testing.assert_allclose(feats, feats_scaled, rtol=1e-3, atol=1e-3)

    # Dead trace produces exact zero feature matrix
    feats_dead = extract_trace_features(prep_c.gather.traces[2], prep_z.gather.traces[2], fs)
    assert np.all(feats_dead == 0.0)


def test_training_config_blocks_data_leakage_seeds() -> None:
    """TrainingConfig must reject identical train/val seeds or reserved benchmark seed=42."""
    with pytest.raises(ValueError, match="strictly different"):
        TrainingConfig(train_seed=100, val_seed=100)

    with pytest.raises(ValueError, match="reserved benchmark"):
        TrainingConfig(train_seed=42, val_seed=200)

    with pytest.raises(ValueError, match="reserved benchmark"):
        TrainingConfig(train_seed=100, val_seed=42)


def test_shipped_lightgbm_model_artifact_exists_under_5mb_and_picks_accurately() -> None:
    """Trained LightGBM model artifact must be <5 MB and accurately pick unseen gathers."""
    assert DEFAULT_MODEL_PATH.exists(), f"Missing model artifact: {DEFAULT_MODEL_PATH}"
    assert DEFAULT_MODEL_PATH.stat().st_size < MAX_MODEL_SIZE_BYTES

    picker = LightGBMFirstBreakPicker(MLPickerConfig(model_path=DEFAULT_MODEL_PATH))

    for wavelet in ("minimum_phase", "ricker"):
        w: WaveletType = wavelet
        syn = generate_synthetic_gather(
            SyntheticConfig(
                n_traces=16,
                wavelet_type=w,
                snr_db=14.0,
                dead_trace_indices=(3,),
                corrupted_trace_indices=(10,),
                seed=505,
            )
        )
        res = picker.pick_gather(syn.gather)
        assert res.picks.method == "lightgbm"
        assert res.probabilities.shape == (syn.gather.n_traces, syn.gather.n_samples)
        assert np.all((res.probabilities >= 0.0) & (res.probabilities <= 1.0))
        assert bool(res.picks.valid_mask[3]) is False
        assert bool(res.picks.valid_mask[10]) is False

        healthy = res.picks.valid_mask
        err_ms = np.abs(res.picks.pick_times_s[healthy] - syn.first_breaks_s[healthy]) * 1000.0
        assert float(np.median(err_ms)) <= 1.5


def test_physics_filter_repairs_gross_outliers_and_enforces_monotonicity() -> None:
    """Physics filter should repair severe spike outliers on a 2-layer concave curve."""
    offsets = np.arange(2.0, 50.0, 2.0, dtype=np.float64)
    # 2-layer concave refraction traveltime curve (V1=500 m/s, V2=1800 m/s)
    t_direct = offsets / 500.0 + 0.015
    t_head = offsets / 1800.0 + 0.032
    truth = np.minimum(t_direct, t_head)

    noisy = truth.copy()
    # Inject 4 severe outliers (early noise trigger, late coda jump, monotonicity inversion)
    noisy[5] = 0.008  # -22 ms early spike
    noisy[11] = 0.145  # +100 ms late jump
    noisy[17] = 0.012  # gross monotonicity inversion
    noisy[22] = 0.210  # far-offset late jump

    res = filter_picks_physics(offsets, noisy, config=PhysicsFilterConfig())
    for bad_idx in (5, 11, 17, 22):
        assert bool(res.outlier_mask[bad_idx]) is True
        assert bool(res.repaired_mask[bad_idx]) is True

    # Repaired curve must be strictly monotonically non-decreasing with offset
    assert np.all(np.diff(res.filtered_times_s) >= -1e-9)

    # All repaired picks should stay close to true 2-layer refraction traveltimes
    err_ms = np.abs(res.filtered_times_s - truth) * 1000.0
    assert float(np.max(err_ms)) < 4.0
    assert float(np.median(err_ms)) < 0.5


def test_physics_filter_handles_unsorted_offsets_and_invalid_config() -> None:
    """Physics filter should handle arbitrary offset ordering and reject bad velocity bounds."""
    with pytest.raises(ValueError, match="Velocity bounds"):
        PhysicsFilterConfig(min_velocity_m_s=2000.0, max_velocity_m_s=1000.0)

    offsets = np.array([12.0, 4.0, 20.0, 8.0, 16.0, 24.0], dtype=np.float64)
    times = 0.015 + offsets / 600.0
    times[2] = 0.150  # outlier at offset 20 m

    res = filter_picks_physics(offsets, times)
    assert bool(res.outlier_mask[2]) is True
    order = np.argsort(offsets)
    assert np.all(np.diff(res.filtered_times_s[order]) >= -1e-9)


def test_hybrid_ensemble_confidence_scoring_and_flagging() -> None:
    """Hybrid ensemble should yield calibrated confidence scores and clear HIL flags."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=24,
            wavelet_type="minimum_phase",
            snr_db=14.0,
            add_mains_hum=True,
            mains_hum_ratio=0.12,
            apply_far_offset_attenuation=True,
            dead_trace_indices=(6,),
            corrupted_trace_indices=(15,),
            seed=606,
        )
    )
    res = pick_gather_ensemble(syn.gather, EnsembleConfig())

    assert res.n_traces == 24
    assert res.flagged_reasons[6] == "dead_channel"
    assert res.confidence_levels[6] == "low"
    assert res.flagged_reasons[15] == "corrupted_channel"
    assert res.confidence_levels[15] == "low"

    healthy = res.valid_mask
    assert np.all((res.confidence_scores[healthy] >= 0.0) & (res.confidence_scores[healthy] <= 1.0))
    assert sum(1 for lv in res.confidence_levels if lv == "high") >= 12

    err_ms = np.abs(res.pick_times_s[healthy] - syn.first_breaks_s[healthy]) * 1000.0
    assert float(np.mean(err_ms)) <= 1.5
    assert float(np.mean(err_ms <= 2.0)) >= 0.90

    # Monotonicity on healthy traces
    valid_idx = np.flatnonzero(healthy)
    order = valid_idx[np.argsort(syn.gather.offsets_m[valid_idx])]
    assert np.all(np.diff(res.pick_times_s[order]) >= -1e-6)


def test_estimate_local_snr_db_positive_on_signal_and_nan_on_dead() -> None:
    """Local SNR estimator should return positive dB on clean arrivals and NaN on dead traces."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=4,
            snr_db=18.0,
            add_mains_hum=False,
            dead_trace_indices=(1,),
            corrupted_trace_indices=(),
            seed=707,
        )
    )
    snr_live = estimate_local_snr_db(
        syn.gather.traces[0], float(syn.first_breaks_s[0]), syn.gather.sampling_rate_hz
    )
    snr_dead = estimate_local_snr_db(
        syn.gather.traces[1], 0.03, syn.gather.sampling_rate_hz
    )
    assert snr_live > 10.0
    assert np.isnan(snr_dead)


def test_sample_segy_consistency_with_hybrid_ensemble() -> None:
    """Hybrid ensemble must produce monotonic, consistent picks on bundled sample SEG-Y."""
    gather = read_seismic_file(SAMPLE_SEGY_PATH)
    res = pick_gather_ensemble(gather)

    assert res.qc.dead_indices == (11,)
    assert res.flagged_reasons[11] == "dead_channel"
    assert res.n_picked == 23

    valid_idx = np.flatnonzero(res.valid_mask)
    order = valid_idx[np.argsort(gather.offsets_m[valid_idx])]
    sorted_times = res.pick_times_s[order]
    sorted_offsets = gather.offsets_m[order]

    # Strict offset-time monotonicity
    assert np.all(np.diff(sorted_times) >= -1e-6)

    # Plausible bulk apparent P-wave velocity across the spread (300 - 3500 m/s)
    total_dx = float(sorted_offsets[-1] - sorted_offsets[0])
    total_dt = float(sorted_times[-1] - sorted_times[0])
    assert total_dt > 0.0
    bulk_velocity = total_dx / total_dt
    assert 400.0 <= bulk_velocity <= 2500.0

    # High overall confidence on clean 15 dB sample gather
    assert float(np.mean(res.confidence_scores[valid_idx])) >= 0.65


def test_hybrid_ensemble_resists_loud_ground_roll_and_early_near_offset() -> None:
    """Hybrid+Physics must pick true first breaks under 10x louder dispersive ground roll."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=20,
            near_offset_m=2.5,
            receiver_spacing_m=4.0,
            sampling_rate_hz=2000.0,
            record_length_s=0.50,
            layer_model=LayerModel(
                velocities_m_s=(420.0, 1450.0, 2800.0),
                thicknesses_m=(5.5, 11.0),
            ),
            wavelet_type="minimum_phase",
            dominant_freq_hz=60.0,
            snr_db=14.0,
            add_mains_hum=False,
            apply_far_offset_attenuation=True,
            dead_trace_indices=(8,),
            corrupted_trace_indices=(),
            trigger_delay_s=0.0,  # Near-offset arrival ~6.0 ms (<10 ms!)
            add_ground_roll=True,
            ground_roll_velocity_m_s=185.0,
            ground_roll_freq_hz=20.0,
            ground_roll_amp_ratio=10.0,
            seed=909,
        )
    )
    assert float(syn.first_breaks_s[0]) < 0.010

    res = pick_gather_ensemble(syn.gather)
    healthy = res.valid_mask
    err_ms = np.abs(res.pick_times_s[healthy] - syn.first_breaks_s[healthy]) * 1000.0

    # Must stay tightly locked onto the first break, not the 10x louder surface wave
    assert float(np.mean(err_ms)) <= 2.5
    assert float(np.median(err_ms)) <= 2.0
    # Even the early <10 ms near-offset channel must be picked accurately
    assert float(abs(res.pick_times_s[0] - syn.first_breaks_s[0]) * 1000.0) <= 3.0


def test_resolve_model_path_priority_and_relative_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Model path resolver must honor explicit -> models_dir -> cwd/repo -> package asset."""
    import json

    from stratascan.picking import ml_picker

    explicit = tmp_path / "custom.txt"
    explicit.write_text("dummy", encoding="utf-8")
    assert resolve_model_path(explicit_path=explicit) == explicit

    models_dir = tmp_path / "custom_models"
    models_dir.mkdir()
    dir_model = models_dir / DEFAULT_MODEL_FILENAME
    dir_model.write_text("dummy2", encoding="utf-8")
    assert resolve_model_path(models_dir=models_dir) == dir_model

    # Default call outside repo CWD still finds bundled repo models for both P and SH
    monkeypatch.chdir(tmp_path)
    resolved_p = resolve_model_path(wave_type="P")
    resolved_sh = resolve_model_path(wave_type="SH")
    assert resolved_p.is_file() and resolved_p.name == "first_break_lgbm_p.txt"
    assert resolved_sh.is_file() and resolved_sh.name == "first_break_lgbm_sh.txt"

    # When repo models dir is absent, importlib.resources wheel-asset fallback must trigger
    wheel_asset_dir = tmp_path / "wheel_assets"
    wheel_asset_dir.mkdir()
    wheel_p = wheel_asset_dir / "first_break_lgbm_p.txt"
    wheel_p.write_text("wheel_asset_model", encoding="utf-8")
    monkeypatch.setattr(ml_picker, "_MODELS_DIR", tmp_path / "missing_repo_models")
    monkeypatch.setattr(ml_picker.resources, "files", lambda _pkg: wheel_asset_dir)
    assert resolve_model_path(wave_type="P") == wheel_p

    # Shipped metadata JSONs must not leak absolute host paths
    for fname in ("first_break_lgbm_p.txt", "first_break_lgbm_sh.txt"):
        meta_path = (
            Path(__file__).resolve().parents[2] / "models" / fname
        ).with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["model_path"] == fname
        assert "/" not in meta["model_path"] and "\\" not in meta["model_path"]


def test_physics_filter_pinned_mask_anchors_without_shifting() -> None:
    """Pinned human picks must remain exact and anchor nearby outlier traces."""
    from stratascan.picking.physics_filter import filter_picks_physics

    offsets = np.arange(2.0, 26.0, 2.0, dtype=np.float64)
    truth = 0.010 + offsets / 500.0
    picks = truth.copy()
    # Human pins trace 5 slightly lower than its previous noisy value, and trace 4 is an outlier
    picks[4] = 0.120  # +100 ms outlier
    picks[5] = truth[5] - 0.004  # intentionally pinned earlier than strict monotonicity neighbor
    pinned = np.zeros_like(picks, dtype=np.bool_)
    pinned[5] = True

    res = filter_picks_physics(offsets, picks, pinned_mask=pinned)
    assert res.filtered_times_s[5] == pytest.approx(picks[5], abs=1e-9)
    assert bool(res.outlier_mask[5]) is False
    assert bool(res.repaired_mask[5]) is False
    assert bool(res.outlier_mask[4]) is True
    assert abs(res.filtered_times_s[4] - truth[4]) < 0.015


def test_ensemble_pre_filter_hil_mute_and_override() -> None:
    """Muted traces must be excluded pre-filter and manual overrides must stay pinned."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=16,
            snr_db=12.0,
            dead_trace_indices=(),
            corrupted_trace_indices=(),
            seed=712,
        )
    )
    override_time = float(syn.first_breaks_s[4]) + 0.002
    res = pick_gather_ensemble(
        syn.gather,
        muted_indices={2, 9},
        manual_overrides_s={4: override_time},
    )
    assert res.processed_traces is not None
    assert res.processed_traces.shape == syn.gather.traces.shape
    assert res.muted_indices == (2, 9)
    assert res.manual_override_indices == (4,)

    # Muted traces are NaN and excluded from component pickers
    for m_idx in (2, 9):
        assert not np.isfinite(res.pick_times_s[m_idx])
        assert res.flagged_reasons[m_idx] == "manual_muted"
        assert bool(res.sta_lta_result.valid_mask[m_idx]) is False
        assert bool(res.aic_result.valid_mask[m_idx]) is False
        assert bool(res.ml_result.picks.valid_mask[m_idx]) is False

    # Manual override stays exact with 1.0 confidence
    assert res.pick_times_s[4] == pytest.approx(override_time, abs=1e-9)
    assert res.confidence_scores[4] == pytest.approx(1.0)
    assert res.flagged_reasons[4] == "manual_hil_override"


def test_smooth_probabilities_sigma_sensitivity() -> None:
    """Gaussian probability smoothing must depend continuously on sigma_samples."""
    from stratascan.picking.ml_picker import _smooth_probabilities

    spike = np.zeros((1, 51), dtype=np.float64)
    spike[0, 25] = 1.0
    sharp = _smooth_probabilities(spike, sigma_samples=0.5)
    broad = _smooth_probabilities(spike, sigma_samples=2.5)
    assert sharp[0, 25] > broad[0, 25]
    assert broad[0, 22] > sharp[0, 22]


def test_ml_picker_rejects_feature_name_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LightGBMFirstBreakPicker must fail if booster feature names do not match FEATURE_NAMES."""
    import lightgbm as lgb

    fake_model = tmp_path / "bad_features.txt"
    fake_model.write_text("dummy", encoding="utf-8")

    class _FakeBooster:
        def __init__(self, model_file: str) -> None:
            self._file = model_file

        def feature_name(self) -> list[str]:
            return [*FEATURE_NAMES[:-1], "wrong_feature_name"]

    monkeypatch.setattr(lgb, "Booster", _FakeBooster)
    with pytest.raises(ValueError, match="FEATURE_NAMES"):
        LightGBMFirstBreakPicker(MLPickerConfig(model_path=fake_model))


def test_training_config_blocks_reserved_benchmark_seeds() -> None:
    """TrainingConfig must reject any reserved benchmark seed (42, 43, 44)."""
    from stratascan.picking.ml_picker import RESERVED_BENCHMARK_SEEDS, TrainingConfig

    assert {42, 43, 44}.issubset(RESERVED_BENCHMARK_SEEDS)
    for bad_seed in (42, 43, 44):
        with pytest.raises(ValueError, match="benchmark"):
            TrainingConfig(train_seed=bad_seed)
        with pytest.raises(ValueError, match="benchmark"):
            TrainingConfig(val_seed=bad_seed)


def test_physics_filter_sh_mode_and_boundary_outlier_repair() -> None:
    """SH PhysicsFilterConfig must preserve 100 m/s ZE curves and repair boundary outliers."""
    from stratascan.picking.physics_filter import PhysicsFilterConfig, filter_picks_physics

    offsets = np.arange(2.0, 50.0, 2.0, dtype=np.float64)
    sh_cfg = PhysicsFilterConfig.for_wave_type("SH")
    ze_picks = 0.005 + offsets / 100.0
    res_clean = filter_picks_physics(offsets, ze_picks, config=sh_cfg)
    assert not np.any(res_clean.outlier_mask)
    np.testing.assert_allclose(res_clean.filtered_times_s, ze_picks, atol=1e-4)

    # Boundary far-offset trace with +30 ms noise spike must not self-leverage reference curve
    p_cfg = PhysicsFilterConfig.for_wave_type("P")
    p_picks = 0.010 + offsets / 1000.0
    noisy = p_picks.copy()
    noisy[-1] += 0.030
    scores = np.ones_like(noisy)
    scores[-1] = 0.20
    res_boundary = filter_picks_physics(offsets, noisy, scores=scores, config=p_cfg)
    assert bool(res_boundary.outlier_mask[-1]) is True
    assert bool(res_boundary.repaired_mask[-1]) is True
    assert abs(res_boundary.filtered_times_s[-1] - p_picks[-1]) < 0.004


def test_sh_inverted_polarity_ze_end_to_end() -> None:
    """End-to-end SH picking + refraction + TBDY classification for inverted-polarity ZE soil."""
    from stratascan.modeling.refraction import fit_refraction_model
    from stratascan.modeling.vs30 import compute_vs30_from_refraction_model
    from stratascan.preprocessing.filters import PreprocessingConfig
    from stratascan.standards.tbdy2018 import classify_tbdy2018

    syn = generate_synthetic_gather(
        SyntheticConfig(
            layer_model=LayerModel(velocities_m_s=(100.0, 170.0), thicknesses_m=(6.0,)),
            dominant_freq_hz=25.0,
            polarity=-1,
            snr_db=12.0,
            record_length_s=0.60,
            dead_trace_probability=0.0,
            corrupted_trace_probability=0.0,
            seed=1234,
        )
    )
    res = pick_gather_ensemble(
        syn.gather,
        EnsembleConfig(
            wave_type="SH",
            prep_config=PreprocessingConfig(
                bandpass_low_hz=8.0,
                bandpass_high_hz=120.0,
                zero_phase=False,
            ),
        ),
    )
    mae_ms = float(np.mean(np.abs(res.pick_times_s - syn.first_breaks_s)) * 1000.0)
    assert mae_ms < 2.0

    ref = fit_refraction_model(syn.gather.offsets_m, res.pick_times_s, wave_type="SH")
    vs30 = compute_vs30_from_refraction_model(ref)
    cls = classify_tbdy2018(vs30.vs30_m_s)
    assert vs30.vs30_m_s < 180.0
    assert cls.soil_class.value == "ZE"


def test_physics_filter_min_slowness_prevents_flat_plateau() -> None:
    """Minimum-slowness isotonic regression must maintain positive slowness slope >= 1/V_max."""
    from stratascan.picking.physics_filter import PhysicsFilterConfig, filter_picks_physics

    offsets = np.arange(5.0, 50.0, 5.0, dtype=np.float64)
    # Inverted noisy dip in the middle that naive PAVA would flatten to constant dt=0
    picks = np.array([0.050, 0.052, 0.055, 0.053, 0.051, 0.050, 0.054, 0.058, 0.060])
    cfg = PhysicsFilterConfig(min_velocity_m_s=150.0, max_velocity_m_s=4000.0)
    res = filter_picks_physics(offsets, picks, config=cfg)

    diffs = np.diff(res.filtered_times_s)
    dx = np.diff(offsets)
    min_expected_dt = dx / cfg.max_velocity_m_s - 1e-9
    assert np.all(diffs >= min_expected_dt), f"Flat zero-slowness plateau detected: {diffs}"


def test_synthetic_coda_preserves_pre_arrival_and_elevates_coda() -> None:
    """Synthetic scattered coda must never contaminate pre-arrival window while elevating coda."""
    base_kwargs = {
        "n_traces": 8,
        "snr_db": 20.0,
        "add_mains_hum": False,
        "dead_trace_probability": 0.0,
        "corrupted_trace_probability": 0.0,
        "seed": 314,
    }
    no_coda = generate_synthetic_gather(SyntheticConfig(**base_kwargs, add_coda=False))
    with_coda = generate_synthetic_gather(
        SyntheticConfig(**base_kwargs, add_coda=True, coda_amp_ratio=0.25)
    )
    for i in range(8):
        fb_idx = int(no_coda.first_break_samples[i])
        np.testing.assert_allclose(
            with_coda.gather.traces[i, :fb_idx],
            no_coda.gather.traces[i, :fb_idx],
            atol=1e-12,
        )
    post_diff = np.mean(np.abs(with_coda.gather.traces - no_coda.gather.traces))
    assert post_diff > 1e-4


def test_feature_names_decoupled_from_aic() -> None:
    """ML feature vector must stay 35-dimensional and completely independent of Maeda AIC."""
    assert N_FEATURES == 35
    assert not any("aic" in name for name in FEATURE_NAMES)


def test_train_lightgbm_picker_smoke_and_load(tmp_path: Path) -> None:
    """Tiny 2-gather training smoke test must produce valid reloadable native artifacts."""
    from stratascan.picking.ml_picker import TrainingConfig, train_lightgbm_picker

    out_model = tmp_path / "smoke_p.txt"
    summary = train_lightgbm_picker(
        TrainingConfig(
            wave_type="P",
            train_seed=111,
            val_seed=222,
            n_train_gathers=2,
            n_val_gathers=1,
            n_traces_per_gather=8,
            num_boost_round=8,
            output_model_path=out_model,
        )
    )
    assert out_model.exists()
    assert out_model.with_suffix(".meta.json").exists()
    assert summary.best_iteration >= 1
    assert tuple(summary.feature_names) == FEATURE_NAMES
    reloaded = LightGBMFirstBreakPicker(MLPickerConfig(model_path=out_model, wave_type="P"))
    assert reloaded.model_path == out_model


def test_v031_physics_lexsort_determinism_and_classical_ml_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify G-01 deterministic symmetric tie-breaking and G-02 classical ML bypass."""
    from stratascan.picking import ensemble as ens_mod

    # G-01: Symmetric offsets produce bit-identical reference curves regardless of input permutation
    offsets = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0], dtype=np.float64)
    picks = np.array([0.005, 0.010, 0.015, 0.020, 0.024, 0.028, 0.032, 0.036], dtype=np.float64)
    res_fwd = filter_picks_physics(offsets, picks)
    perm = np.array([7, 0, 6, 1, 5, 2, 4, 3])
    res_perm = filter_picks_physics(offsets[perm], picks[perm])
    inv_perm = np.argsort(perm)
    np.testing.assert_allclose(
        res_fwd.reference_curve_s, res_perm.reference_curve_s[inv_perm], atol=0.0
    )

    # G-02: Classical picker_modes must never instantiate or call LightGBM
    def _boom(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("LightGBM must not be invoked in classical picker_mode")

    monkeypatch.setattr(ens_mod, "LightGBMFirstBreakPicker", _boom)
    syn = generate_synthetic_gather(SyntheticConfig(n_traces=12, seed=77))
    for mode in ("aic_physics", "sta_lta_physics"):
        out = pick_gather_ensemble(
            syn.gather,
            config=EnsembleConfig(picker_mode=mode),
            ml_picker=None,
        )
        assert int(np.sum(out.valid_mask)) >= 10
        assert not np.any(out.ml_result.picks.valid_mask)
        assert all(r != "low_ml_confidence" for r in out.flagged_reasons)
