"""Reproducible SNR benchmark comparing STA/LTA, AIC, LightGBM, and Hybrid+Physics Ensemble.

Evaluates MAE (ms), RMSE (ms), and within-2 ms accuracy on a fixed held-out test set
(`seed=42`, strictly disjoint from LightGBM `train_seed=100` / `val_seed=200`) across:
- 2-5 dB (low SNR)
- 5-10 dB (medium SNR)
- 10-20 dB (high SNR)

Also reports:
- Causal (`zero_phase=False`) vs Zero-Phase (`zero_phase=True`) filter bias & accuracy comparison
- End-to-end consistency verification on `data/sample/sample_refraction_24ch.sgy`

Usage:
    python benchmarks/run_benchmark.py
    python benchmarks/run_benchmark.py --gathers-per-bucket 12 --seed 42
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from stratascan.io.reader import read_seismic_file
from stratascan.io.synthetic import (
    LayerModel,
    SyntheticConfig,
    SyntheticGather,
    WaveletType,
    compute_refraction_first_breaks,
    generate_synthetic_gather,
)
from stratascan.logging import configure_logging
from stratascan.modeling.refraction import fit_refraction_model
from stratascan.modeling.vs30 import VsLayer, compute_vs30, compute_vs30_from_refraction_model
from stratascan.picking.aic import AICConfig, pick_gather_aic
from stratascan.picking.ensemble import EnsembleConfig, pick_gather_ensemble
from stratascan.picking.features import preprocess_dual_phase
from stratascan.picking.ml_picker import (
    DEFAULT_MODEL_PATH,
    LightGBMFirstBreakPicker,
    MLPickerConfig,
)
from stratascan.picking.sta_lta import STALTAConfig, pick_gather_sta_lta
from stratascan.preprocessing.filters import PreprocessingConfig
from stratascan.standards.tbdy2018 import classify_tbdy2018

SNR_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("2-5 dB", 2.0, 5.0),
    ("5-10 dB", 5.0, 10.0),
    ("10-20 dB", 10.0, 20.0),
)

SAMPLE_SEGY_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_refraction_24ch.sgy"
)
REFRAPY_EX2_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "sample" / "refrapy_ex2_shot1.dat"
)
REFRAPY_EX2_GT_MS: tuple[float, ...] = (
    5.067, 23.665, 38.416, 52.205, 64.069, 68.559, 70.589, 72.620,
    74.651, 80.103, 81.385, 82.989, 83.550, 84.111, 84.672, 85.554,
    86.997, 88.119, 90.471, 92.822, 95.174, 96.670, 98.167, 99.663,
)

METHODS: tuple[str, ...] = ("STA/LTA", "AIC", "LightGBM", "Hybrid+Physics")


@dataclass(frozen=True)
class BenchmarkRow:
    """Aggregated accuracy metrics for one picker in one SNR bucket."""

    snr_bucket: str
    method: str
    n_traces: int
    mae_ms: float
    rmse_ms: float
    within_2ms_pct: float
    pick_rate_pct: float


@dataclass(frozen=True)
class FilterComparisonRow:
    """Overall causal (`zero_phase=False`) vs zero-phase (`zero_phase=True`) filter comparison."""

    filter_mode: str
    method: str
    n_traces: int
    signed_bias_ms: float
    mae_ms: float
    rmse_ms: float
    within_2ms_pct: float


@dataclass(frozen=True)
class SampleConsistencyReport:
    """Consistency verification summary on `data/sample/sample_refraction_24ch.sgy`."""

    file_path: str
    n_traces: int
    n_picked: int
    dead_trace_indices: tuple[int, ...]
    corrupted_trace_indices: tuple[int, ...]
    is_monotonic: bool
    min_pick_ms: float
    max_pick_ms: float
    mean_confidence: float
    high_count: int
    medium_count: int
    low_count: int


@dataclass(frozen=True)
class SHClassificationReport:
    """Suite 3 SH shear-wave & TBDY 2018 ZE evaluation summary."""

    n_gathers: int
    picker_rows: list[BenchmarkRow]
    vs30_mae_m_s: float
    soil_class_accuracy_pct: float
    ze_recall_pct: float
    n_ze_true: int


@dataclass(frozen=True)
class RealFieldReport:
    """Evaluated benchmark against MIT Refrapy `refrapy_ex2_shot1.dat` human ground truth."""

    file_path: str
    n_traces: int
    picker_rows: list[BenchmarkRow]
    layer_velocities_m_s: tuple[float, ...]
    refraction_rmse_ms: float


def _evaluate_errors(
    snr_bucket: str,
    method: str,
    errors_ms: list[float],
    total_healthy: int,
) -> BenchmarkRow:
    """Compute MAE, RMSE, and within-2 ms accuracy from signed pick residuals (ms)."""
    n_picked = len(errors_ms)
    pick_rate_pct = (100.0 * n_picked / total_healthy) if total_healthy > 0 else 0.0
    if n_picked == 0:
        return BenchmarkRow(
            snr_bucket=snr_bucket,
            method=method,
            n_traces=0,
            mae_ms=float("nan"),
            rmse_ms=float("nan"),
            within_2ms_pct=0.0,
            pick_rate_pct=0.0,
        )

    abs_err = np.abs(np.asarray(errors_ms, dtype=np.float64))
    return BenchmarkRow(
        snr_bucket=snr_bucket,
        method=method,
        n_traces=n_picked,
        mae_ms=float(np.mean(abs_err)),
        rmse_ms=float(np.sqrt(np.mean(abs_err * abs_err))),
        within_2ms_pct=float(100.0 * np.mean(abs_err <= 2.0)),
        pick_rate_pct=pick_rate_pct,
    )


def _evaluate_filter_row(
    filter_mode: str,
    method: str,
    errors_ms: list[float],
) -> FilterComparisonRow:
    """Summarize signed bias, MAE, RMSE, and ±2 ms accuracy for filter-mode comparison."""
    arr = np.asarray(errors_ms, dtype=np.float64)
    abs_err = np.abs(arr)
    return FilterComparisonRow(
        filter_mode=filter_mode,
        method=method,
        n_traces=int(arr.size),
        signed_bias_ms=float(np.mean(arr)),
        mae_ms=float(np.mean(abs_err)),
        rmse_ms=float(np.sqrt(np.mean(abs_err * abs_err))),
        within_2ms_pct=float(100.0 * np.mean(abs_err <= 2.0)),
    )


def _generate_benchmark_suite(
    *,
    gathers_per_bucket: int,
    n_traces: int,
    seed: int,
) -> list[tuple[str, list[SyntheticGather]]]:
    """Generate exact Phase 2/3 held-out benchmark gathers across the 3 SNR buckets."""
    rng = np.random.default_rng(seed)
    wavelets: tuple[WaveletType, ...] = ("ricker", "minimum_phase")
    suite: list[tuple[str, list[SyntheticGather]]] = []

    for bucket_idx, (bucket_label, snr_low, snr_high) in enumerate(SNR_BUCKETS):
        snr_targets = np.linspace(snr_low, snr_high, num=gathers_per_bucket)
        gathers: list[SyntheticGather] = []
        for g_idx in range(gathers_per_bucket):
            wavelet = wavelets[(bucket_idx + g_idx) % len(wavelets)]
            v1 = float(rng.uniform(350.0, 550.0))
            v2 = float(rng.uniform(1000.0, 1500.0))
            v3 = float(rng.uniform(2200.0, 3200.0))
            h1 = float(rng.uniform(3.0, 5.5))
            h2 = float(rng.uniform(7.0, 12.0))
            dom_freq = float(rng.uniform(50.0, 80.0))
            hum_ratio = float(rng.uniform(0.08, 0.20))

            syn_cfg = SyntheticConfig(
                n_traces=n_traces,
                near_offset_m=2.0,
                receiver_spacing_m=2.0,
                sampling_rate_hz=2000.0,
                record_length_s=0.25,
                layer_model=LayerModel(velocities_m_s=(v1, v2, v3), thicknesses_m=(h1, h2)),
                wavelet_type=wavelet,
                dominant_freq_hz=dom_freq,
                snr_db=float(snr_targets[g_idx]),
                add_mains_hum=True,
                mains_freq_hz=50.0,
                mains_hum_ratio=hum_ratio,
                apply_far_offset_attenuation=True,
                dead_trace_probability=0.04,
                corrupted_trace_probability=0.04,
                seed=int(seed + bucket_idx * 1000 + g_idx),
            )
            gathers.append(generate_synthetic_gather(syn_cfg))
        suite.append((bucket_label, gathers))

    return suite


def run_benchmark(
    *,
    gathers_per_bucket: int = 12,
    n_traces: int = 24,
    seed: int = 42,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> tuple[list[BenchmarkRow], list[FilterComparisonRow]]:
    """Run fair P-wave SNR benchmark (all methods Causal zero_phase=False vs Dual-Phase ML)
    plus an explicit Causal vs Zero-Phase filter ablation table."""
    prep_causal_cfg = PreprocessingConfig(
        detrend_mode="linear",
        notch_freq_hz=50.0,
        notch_harmonics=(1, 3),
        notch_method="harmonic",
        bandpass_low_hz=15.0,
        bandpass_high_hz=180.0,
        bandpass_order=2,
        zero_phase=False,
        normalization="peak",
    )
    prep_zp_cfg = PreprocessingConfig(
        detrend_mode="linear",
        notch_freq_hz=50.0,
        notch_harmonics=(1, 3),
        notch_method="harmonic",
        bandpass_low_hz=15.0,
        bandpass_high_hz=180.0,
        bandpass_order=2,
        zero_phase=True,
        normalization="peak",
    )
    sta_lta_cfg = STALTAConfig.for_wave_type("P")
    aic_cfg = AICConfig()
    ml_picker = LightGBMFirstBreakPicker(MLPickerConfig(model_path=model_path))
    ens_cfg = EnsembleConfig(
        prep_config=prep_causal_cfg,
        sta_lta_config=sta_lta_cfg,
        aic_config=aic_cfg,
        ml_config=MLPickerConfig(model_path=model_path),
        wave_type="P",
    )

    suite = _generate_benchmark_suite(
        gathers_per_bucket=gathers_per_bucket,
        n_traces=n_traces,
        seed=seed,
    )

    rows: list[BenchmarkRow] = []
    all_errors: dict[str, list[float]] = {m: [] for m in METHODS}
    causal_errors: dict[str, list[float]] = {"STA/LTA": [], "AIC": []}
    zp_errors: dict[str, list[float]] = {"STA/LTA": [], "AIC": []}
    total_healthy_overall = 0

    for bucket_label, gathers in suite:
        bucket_errors: dict[str, list[float]] = {m: [] for m in METHODS}
        bucket_healthy = 0

        for syn in gathers:
            prep_causal, prep_zp = preprocess_dual_phase(syn.gather, prep_zp_cfg)
            qc_mask = prep_causal.qc.valid_mask

            sta_c = pick_gather_sta_lta(prep_causal.gather, config=sta_lta_cfg, valid_mask=qc_mask)
            aic_c = pick_gather_aic(prep_causal.gather, config=aic_cfg, valid_mask=qc_mask)
            sta_zp = pick_gather_sta_lta(prep_zp.gather, config=sta_lta_cfg, valid_mask=qc_mask)
            aic_zp = pick_gather_aic(prep_zp.gather, config=aic_cfg, valid_mask=qc_mask)
            ml_res = ml_picker.pick_gather(
                syn.gather,
                prep_causal=prep_causal,
                prep_zero_phase=prep_zp,
                valid_mask=qc_mask,
            )
            ens_res = pick_gather_ensemble(syn.gather, config=ens_cfg, ml_picker=ml_picker)

            faulty_gt = set(syn.dead_trace_indices) | set(syn.corrupted_trace_indices)
            for tr_idx in range(syn.gather.n_traces):
                if tr_idx in faulty_gt:
                    continue
                bucket_healthy += 1
                total_healthy_overall += 1
                truth_s = float(syn.first_breaks_s[tr_idx])

                # Fair primary table: classical pickers & hybrid ensemble use causal filtering
                method_preds = (
                    ("STA/LTA", sta_c.valid_mask[tr_idx], sta_c.pick_times_s[tr_idx]),
                    ("AIC", aic_c.valid_mask[tr_idx], aic_c.pick_times_s[tr_idx]),
                    (
                        "LightGBM",
                        ml_res.picks.valid_mask[tr_idx],
                        ml_res.picks.pick_times_s[tr_idx],
                    ),
                    ("Hybrid+Physics", ens_res.valid_mask[tr_idx], ens_res.pick_times_s[tr_idx]),
                )
                for name, ok, pred_t in method_preds:
                    if bool(ok) and np.isfinite(pred_t):
                        err_ms = (float(pred_t) - truth_s) * 1000.0
                        bucket_errors[name].append(err_ms)
                        all_errors[name].append(err_ms)

                if bool(sta_zp.valid_mask[tr_idx]) and np.isfinite(sta_zp.pick_times_s[tr_idx]):
                    zp_errors["STA/LTA"].append(
                        (float(sta_zp.pick_times_s[tr_idx]) - truth_s) * 1000.0
                    )
                if bool(aic_zp.valid_mask[tr_idx]) and np.isfinite(aic_zp.pick_times_s[tr_idx]):
                    zp_errors["AIC"].append(
                        (float(aic_zp.pick_times_s[tr_idx]) - truth_s) * 1000.0
                    )
                if bool(sta_c.valid_mask[tr_idx]) and np.isfinite(sta_c.pick_times_s[tr_idx]):
                    causal_errors["STA/LTA"].append(
                        (float(sta_c.pick_times_s[tr_idx]) - truth_s) * 1000.0
                    )
                if bool(aic_c.valid_mask[tr_idx]) and np.isfinite(aic_c.pick_times_s[tr_idx]):
                    causal_errors["AIC"].append(
                        (float(aic_c.pick_times_s[tr_idx]) - truth_s) * 1000.0
                    )

        for method in METHODS:
            rows.append(
                _evaluate_errors(
                    snr_bucket=bucket_label,
                    method=method,
                    errors_ms=bucket_errors[method],
                    total_healthy=bucket_healthy,
                )
            )

    for method in METHODS:
        rows.append(
            _evaluate_errors(
                snr_bucket="Overall",
                method=method,
                errors_ms=all_errors[method],
                total_healthy=total_healthy_overall,
            )
        )

    filter_rows = [
        _evaluate_filter_row("Causal (zero_phase=False)", "STA/LTA", causal_errors["STA/LTA"]),
        _evaluate_filter_row("Zero-Phase (zero_phase=True)", "STA/LTA", zp_errors["STA/LTA"]),
        _evaluate_filter_row("Causal (zero_phase=False)", "AIC", causal_errors["AIC"]),
        _evaluate_filter_row("Zero-Phase (zero_phase=True)", "AIC", zp_errors["AIC"]),
        _evaluate_filter_row(
            "Dual-Phase (Causal + Zero-Phase)", "LightGBM", all_errors["LightGBM"]
        ),
        _evaluate_filter_row(
            "Dual-Phase + Physics", "Hybrid+Physics", all_errors["Hybrid+Physics"]
        ),
    ]
    return rows, filter_rows


def _collect_picker_suite_rows(
    suite: list[tuple[str, list[SyntheticGather]]],
    *,
    prep_cfg: PreprocessingConfig,
    wave_type: str,
    model_path: Path,
) -> list[BenchmarkRow]:
    """Evaluate Causal STA/LTA, Causal AIC, LightGBM, and Hybrid+Physics on a synthetic suite."""
    wt = "SH" if wave_type == "SH" else "P"
    sta_cfg = STALTAConfig.for_wave_type(wt)
    aic_cfg = AICConfig()
    ml_picker = LightGBMFirstBreakPicker(MLPickerConfig(model_path=model_path))
    ens_cfg = EnsembleConfig(
        prep_config=prep_cfg,
        sta_lta_config=sta_cfg,
        aic_config=aic_cfg,
        ml_config=MLPickerConfig(model_path=model_path),
        wave_type=wt,
    )
    rows: list[BenchmarkRow] = []
    all_errors: dict[str, list[float]] = {m: [] for m in METHODS}
    total_healthy = 0

    for bucket_label, gathers in suite:
        b_errs: dict[str, list[float]] = {m: [] for m in METHODS}
        b_healthy = 0
        for syn in gathers:
            prep_c, prep_z = preprocess_dual_phase(syn.gather, prep_cfg)
            qc_mask = prep_c.qc.valid_mask
            sta_res = pick_gather_sta_lta(prep_c.gather, config=sta_cfg, valid_mask=qc_mask)
            aic_res = pick_gather_aic(prep_c.gather, config=aic_cfg, valid_mask=qc_mask)
            ml_res = ml_picker.pick_gather(
                syn.gather,
                prep_causal=prep_c,
                prep_zero_phase=prep_z,
                valid_mask=qc_mask,
            )
            ens_res = pick_gather_ensemble(syn.gather, config=ens_cfg, ml_picker=ml_picker)

            faulty_gt = set(syn.dead_trace_indices) | set(syn.corrupted_trace_indices)
            for tr_idx in range(syn.gather.n_traces):
                if tr_idx in faulty_gt:
                    continue
                b_healthy += 1
                total_healthy += 1
                truth_s = float(syn.first_breaks_s[tr_idx])
                preds = (
                    ("STA/LTA", sta_res.valid_mask[tr_idx], sta_res.pick_times_s[tr_idx]),
                    ("AIC", aic_res.valid_mask[tr_idx], aic_res.pick_times_s[tr_idx]),
                    (
                        "LightGBM",
                        ml_res.picks.valid_mask[tr_idx],
                        ml_res.picks.pick_times_s[tr_idx],
                    ),
                    ("Hybrid+Physics", ens_res.valid_mask[tr_idx], ens_res.pick_times_s[tr_idx]),
                )
                for name, ok, pred_t in preds:
                    if bool(ok) and np.isfinite(pred_t):
                        err_ms = (float(pred_t) - truth_s) * 1000.0
                        b_errs[name].append(err_ms)
                        all_errors[name].append(err_ms)
        for method in METHODS:
            rows.append(
                _evaluate_errors(bucket_label, method, b_errs[method], b_healthy)
            )
    if len(suite) > 1:
        for method in METHODS:
            rows.append(_evaluate_errors("Overall", method, all_errors[method], total_healthy))
    return rows


def run_ground_roll_benchmark(
    *,
    n_gathers: int = 12,
    n_traces: int = 24,
    seed: int = 43,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> list[BenchmarkRow]:
    """Suite 2 (seed=43): P-wave gathers contaminated with 8-16x Rayleigh ground roll."""
    rng = np.random.default_rng(seed)
    gathers: list[SyntheticGather] = []
    for g_idx in range(n_gathers):
        v1 = float(rng.uniform(360.0, 580.0))
        v2 = v1 + float(rng.uniform(600.0, 1100.0))
        v3 = v2 + float(rng.uniform(700.0, 1300.0))
        h1 = float(rng.uniform(3.5, 6.5))
        h2 = float(rng.uniform(7.0, 12.0))
        offsets_preview = 2.0 + np.arange(n_traces, dtype=np.float64) * 3.5
        delay = float(rng.uniform(0.0, 0.010))
        fb_prev, _ = compute_refraction_first_breaks(
            offsets_preview,
            LayerModel((v1, v2, v3), (h1, h2)),
            trigger_delay_s=delay,
        )
        rec_len = max(0.45, float(np.max(fb_prev)) / 0.75)
        gathers.append(
            generate_synthetic_gather(
                SyntheticConfig(
                    n_traces=n_traces,
                    near_offset_m=2.0,
                    receiver_spacing_m=3.5,
                    sampling_rate_hz=2000.0,
                    record_length_s=rec_len,
                    layer_model=LayerModel((v1, v2, v3), (h1, h2)),
                    wavelet_type="minimum_phase" if g_idx % 2 == 0 else "ricker",
                    dominant_freq_hz=float(rng.uniform(45.0, 75.0)),
                    snr_db=float(np.linspace(4.0, 18.0, num=n_gathers)[g_idx]),
                    add_mains_hum=True,
                    mains_freq_hz=50.0,
                    mains_hum_ratio=float(rng.uniform(0.08, 0.18)),
                    apply_far_offset_attenuation=True,
                    dead_trace_probability=0.04,
                    corrupted_trace_probability=0.04,
                    trigger_delay_s=delay,
                    add_ground_roll=True,
                    ground_roll_velocity_m_s=float(rng.uniform(155.0, 235.0)),
                    ground_roll_freq_hz=float(rng.uniform(16.0, 26.0)),
                    ground_roll_amp_ratio=float(rng.uniform(8.0, 16.0)),
                    seed=int(seed * 100 + g_idx),
                )
            )
        )

    prep_cfg = PreprocessingConfig(
        detrend_mode="linear",
        notch_freq_hz=50.0,
        bandpass_low_hz=15.0,
        bandpass_high_hz=180.0,
        zero_phase=False,
    )
    return _collect_picker_suite_rows(
        [("Ground-Roll (8-16x)", gathers)],
        prep_cfg=prep_cfg,
        wave_type="P",
        model_path=model_path,
    )


def run_sh_ze_benchmark(
    *,
    n_gathers: int = 16,
    n_traces: int = 24,
    seed: int = 44,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> SHClassificationReport:
    """Suite 3 (seed=44): SH shear-wave & TBDY 2018 ZE classification (Vs=80-450 m/s, +-pol)."""
    rng = np.random.default_rng(seed)
    gathers: list[SyntheticGather] = []
    true_models: list[LayerModel] = []
    for g_idx in range(n_gathers):
        # First half covers soft ZE soils (Vs < 180 m/s); second half covers ZD/ZC soils
        if g_idx < n_gathers // 2:
            vs1 = float(rng.uniform(85.0, 145.0))
            vs2 = vs1 + float(rng.uniform(45.0, 110.0))
            h1 = float(rng.uniform(5.0, 12.0))
        else:
            vs1 = float(rng.uniform(160.0, 290.0))
            vs2 = vs1 + float(rng.uniform(100.0, 220.0))
            h1 = float(rng.uniform(5.0, 11.0))

        model = LayerModel(velocities_m_s=(vs1, vs2), thicknesses_m=(h1,))
        true_models.append(model)
        offsets_preview = 2.0 + np.arange(n_traces, dtype=np.float64) * 2.0
        delay = float(rng.uniform(0.0, 0.010))
        fb_prev, _ = compute_refraction_first_breaks(offsets_preview, model, trigger_delay_s=delay)
        rec_len = max(0.50, min(1.50, float(np.max(fb_prev)) / 0.78))
        pol = -1 if g_idx % 2 == 1 else 1
        gathers.append(
            generate_synthetic_gather(
                SyntheticConfig(
                    n_traces=n_traces,
                    near_offset_m=2.0,
                    receiver_spacing_m=2.0,
                    sampling_rate_hz=2000.0,
                    record_length_s=rec_len,
                    layer_model=model,
                    wavelet_type="minimum_phase" if g_idx % 2 == 0 else "ricker",
                    dominant_freq_hz=float(rng.uniform(15.0, 45.0)),
                    polarity=pol,
                    snr_db=float(np.linspace(6.0, 20.0, num=n_gathers)[g_idx]),
                    add_mains_hum=True,
                    mains_freq_hz=50.0,
                    mains_hum_ratio=0.10,
                    apply_far_offset_attenuation=True,
                    dead_trace_probability=0.0,
                    corrupted_trace_probability=0.0,
                    trigger_delay_s=delay,
                    seed=int(seed * 100 + g_idx),
                )
            )
        )

    prep_cfg = PreprocessingConfig(
        detrend_mode="linear",
        notch_freq_hz=50.0,
        bandpass_low_hz=8.0,
        bandpass_high_hz=120.0,
        zero_phase=False,
    )
    picker_rows = _collect_picker_suite_rows(
        [("SH Wave (15-45 Hz)", gathers)],
        prep_cfg=prep_cfg,
        wave_type="SH",
        model_path=model_path,
    )

    ml_picker = LightGBMFirstBreakPicker(MLPickerConfig(model_path=model_path))
    ens_cfg = EnsembleConfig(
        prep_config=prep_cfg,
        ml_config=MLPickerConfig(model_path=model_path),
        wave_type="SH",
    )
    vs30_errs: list[float] = []
    exact_matches = 0
    ze_true = 0
    ze_recalled = 0
    for syn, model in zip(gathers, true_models, strict=True):
        true_vs30 = compute_vs30(
            [
                VsLayer(thickness_m=model.thicknesses_m[0], vs_m_s=model.velocities_m_s[0]),
                VsLayer(thickness_m=None, vs_m_s=model.velocities_m_s[1]),
            ]
        ).vs30_m_s
        true_cls = classify_tbdy2018(true_vs30).soil_class.value

        ens_res = pick_gather_ensemble(syn.gather, config=ens_cfg, ml_picker=ml_picker)
        ref = fit_refraction_model(
            syn.gather.offsets_m,
            ens_res.pick_times_s,
            wave_type="SH",
            valid_mask=ens_res.valid_mask,
        )
        pred_vs30 = compute_vs30_from_refraction_model(ref).vs30_m_s
        pred_cls = classify_tbdy2018(pred_vs30).soil_class.value

        vs30_errs.append(abs(pred_vs30 - true_vs30))
        if pred_cls == true_cls:
            exact_matches += 1
        if true_cls == "ZE":
            ze_true += 1
            if pred_cls == "ZE":
                ze_recalled += 1

    return SHClassificationReport(
        n_gathers=n_gathers,
        picker_rows=picker_rows,
        vs30_mae_m_s=float(np.mean(vs30_errs)),
        soil_class_accuracy_pct=100.0 * exact_matches / n_gathers,
        ze_recall_pct=(100.0 * ze_recalled / ze_true) if ze_true > 0 else 100.0,
        n_ze_true=ze_true,
    )


def run_real_field_benchmark(
    *,
    field_path: Path = REFRAPY_EX2_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> RealFieldReport:
    """Evaluate Causal STA/LTA, AIC, LightGBM, and Hybrid+Physics vs MIT Refrapy GT picks."""
    gather = read_seismic_file(field_path)
    gt_s = np.asarray(REFRAPY_EX2_GT_MS, dtype=np.float64) / 1000.0
    prep_cfg = PreprocessingConfig(notch_freq_hz=50.0, zero_phase=False)
    sta_cfg = STALTAConfig.for_wave_type("P")
    aic_cfg = AICConfig()
    ml_picker = LightGBMFirstBreakPicker(MLPickerConfig(model_path=model_path))
    ens_cfg = EnsembleConfig(
        prep_config=prep_cfg,
        sta_lta_config=sta_cfg,
        aic_config=aic_cfg,
        ml_config=MLPickerConfig(model_path=model_path),
        wave_type="P",
    )

    prep_c, prep_z = preprocess_dual_phase(gather, prep_cfg)
    qc_mask = prep_c.qc.valid_mask
    sta_res = pick_gather_sta_lta(prep_c.gather, config=sta_cfg, valid_mask=qc_mask)
    aic_res = pick_gather_aic(prep_c.gather, config=aic_cfg, valid_mask=qc_mask)
    ml_res = ml_picker.pick_gather(
        gather,
        prep_causal=prep_c,
        prep_zero_phase=prep_z,
        valid_mask=qc_mask,
    )
    ens_res = pick_gather_ensemble(gather, config=ens_cfg, ml_picker=ml_picker)

    errs: dict[str, list[float]] = {m: [] for m in METHODS}
    for i in range(gather.n_traces):
        truth_s = float(gt_s[i])
        for name, ok, pred_t in (
            ("STA/LTA", sta_res.valid_mask[i], sta_res.pick_times_s[i]),
            ("AIC", aic_res.valid_mask[i], aic_res.pick_times_s[i]),
            ("LightGBM", ml_res.picks.valid_mask[i], ml_res.picks.pick_times_s[i]),
            ("Hybrid+Physics", ens_res.valid_mask[i], ens_res.pick_times_s[i]),
        ):
            if bool(ok) and np.isfinite(pred_t):
                errs[name].append((float(pred_t) - truth_s) * 1000.0)

    picker_rows = [
        _evaluate_errors("Real-Field (Refrapy Ex2)", m, errs[m], gather.n_traces)
        for m in METHODS
    ]
    ref = fit_refraction_model(
        gather.offsets_m,
        ens_res.pick_times_s,
        wave_type="P",
        valid_mask=ens_res.valid_mask,
    )
    return RealFieldReport(
        file_path=str(field_path),
        n_traces=gather.n_traces,
        picker_rows=picker_rows,
        layer_velocities_m_s=tuple(round(layer.velocity_m_s, 1) for layer in ref.layers),
        refraction_rmse_ms=round(float(ref.rmse_ms), 2),
    )


def run_sample_consistency_check(
    sample_path: Path = SAMPLE_SEGY_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> SampleConsistencyReport:
    """Run end-to-end Hybrid+Physics consistency check on bundled sample SEG-Y file."""
    gather = read_seismic_file(sample_path)
    picker = LightGBMFirstBreakPicker(MLPickerConfig(model_path=model_path))
    res = pick_gather_ensemble(gather, ml_picker=picker)

    valid_idx = np.flatnonzero(res.valid_mask)
    order = valid_idx[np.argsort(gather.offsets_m[valid_idx])]
    sorted_picks = res.pick_times_s[order]
    is_monotonic = bool(np.all(np.diff(sorted_picks) >= -1e-6)) if sorted_picks.size > 1 else True

    levels = res.confidence_levels
    return SampleConsistencyReport(
        file_path=str(sample_path),
        n_traces=gather.n_traces,
        n_picked=res.n_picked,
        dead_trace_indices=res.qc.dead_indices,
        corrupted_trace_indices=res.qc.corrupted_indices,
        is_monotonic=is_monotonic,
        min_pick_ms=float(np.min(sorted_picks) * 1000.0) if sorted_picks.size else float("nan"),
        max_pick_ms=float(np.max(sorted_picks) * 1000.0) if sorted_picks.size else float("nan"),
        mean_confidence=float(np.mean(res.confidence_scores[valid_idx])) if valid_idx.size else 0.0,
        high_count=sum(1 for lv in levels if lv == "high"),
        medium_count=sum(1 for lv in levels if lv == "medium"),
        low_count=sum(1 for lv in levels if lv == "low"),
    )


def format_markdown_table(rows: list[BenchmarkRow]) -> str:
    """Format SNR benchmark rows as a GitHub-flavored Markdown table."""
    header = (
        "| SNR Bucket | Method | Traces | MAE (ms) | RMSE (ms) "
        "| Within ±2 ms (%) | Pick Rate (%) |"
    )
    lines = [
        header,
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r.snr_bucket} | {r.method} | {r.n_traces} | "
            f"{r.mae_ms:.2f} | {r.rmse_ms:.2f} | {r.within_2ms_pct:.1f}% | {r.pick_rate_pct:.1f}% |"
        )
    return "\n".join(lines)


def format_filter_comparison_table(rows: list[FilterComparisonRow]) -> str:
    """Format causal vs zero-phase filter comparison rows as Markdown."""
    header = (
        "| Filter Mode | Method | Traces | Signed Bias (ms) | MAE (ms) "
        "| RMSE (ms) | Within ±2 ms (%) |"
    )
    lines = [
        header,
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r.filter_mode} | {r.method} | {r.n_traces} | {r.signed_bias_ms:+.2f} | "
            f"{r.mae_ms:.2f} | {r.rmse_ms:.2f} | {r.within_2ms_pct:.1f}% |"
        )
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for reproducible Phase 3 benchmark & sample consistency verification."""
    parser = argparse.ArgumentParser(
        description="Benchmark STA/LTA, AIC, LightGBM, and Hybrid+Physics across SNR buckets."
    )
    parser.add_argument(
        "--gathers-per-bucket",
        type=int,
        default=12,
        help="Number of synthetic 24-channel gathers per SNR bucket (default: 12).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Master random seed for held-out test reproduction (default: 42).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to trained LightGBM model text file.",
    )
    parser.add_argument(
        "--real-field",
        action="store_true",
        help="Also benchmark against bundled MIT Refrapy `refrapy_ex2_shot1.dat` GT picks.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write JSON benchmark metrics.",
    )
    args = parser.parse_args()

    configure_logging(level="WARNING", log_format="console")
    rows, filter_rows = run_benchmark(
        gathers_per_bucket=args.gathers_per_bucket,
        seed=args.seed,
        model_path=args.model_path,
    )
    gr_rows = run_ground_roll_benchmark(
        n_gathers=args.gathers_per_bucket,
        model_path=args.model_path,
    )
    sh_report = run_sh_ze_benchmark(model_path=args.model_path)
    sample_report = run_sample_consistency_check(model_path=args.model_path)
    real_field_report = (
        run_real_field_benchmark(model_path=args.model_path) if args.real_field else None
    )

    print(
        f"\nStrataScan v0.2 Fair Benchmark "
        f"(gathers/bucket={args.gathers_per_bucket}, test_seed={args.seed}, "
        f"model={args.model_path.name})\n"
    )
    print("### 1. Suite 1 (seed=42): Fair P-Wave Comparison (Causal Filters vs Dual-Phase ML)\n")
    print(format_markdown_table(rows))
    print(
        "\n### 2. Causal (`zero_phase=False`) vs Zero-Phase (`zero_phase=True`) Filter Ablation\n"
    )
    print(format_filter_comparison_table(filter_rows))
    print("\n### 3. Suite 2 (seed=43): P-Wave with 8-16x Rayleigh Ground Roll\n")
    print(format_markdown_table(gr_rows))
    print("\n### 4. Suite 3 (seed=44): SH Shear-Wave & TBDY 2018 ZE Verification\n")
    print(format_markdown_table(sh_report.picker_rows))
    print(
        f"\n- SH Gathers: {sh_report.n_gathers} (ZE true count: {sh_report.n_ze_true}) | "
        f"Vs30 MAE: {sh_report.vs30_mae_m_s:.1f} m/s | "
        f"Soil Class Accuracy: {sh_report.soil_class_accuracy_pct:.1f}% | "
        f"ZE Recall: {sh_report.ze_recall_pct:.1f}%"
    )
    print("\n### 5. Sample SEG-Y Consistency Check (`data/sample/sample_refraction_24ch.sgy`)\n")
    print(
        f"- Traces: {sample_report.n_traces} | Picked: {sample_report.n_picked} | "
        f"Dead: {sample_report.dead_trace_indices} | "
        f"Corrupted: {sample_report.corrupted_trace_indices}"
    )
    print(
        f"- Offset-Time Monotonicity: {'PASS' if sample_report.is_monotonic else 'FAIL'} | "
        f"Pick Range: {sample_report.min_pick_ms:.2f}–{sample_report.max_pick_ms:.2f} ms"
    )
    print(
        f"- Mean Confidence: {sample_report.mean_confidence:.3f} | "
        f"Levels -> high={sample_report.high_count}, "
        f"medium={sample_report.medium_count}, low={sample_report.low_count}\n"
    )
    if real_field_report is not None:
        print(
            "### 6. Real-Field Evaluation (`data/sample/refrapy_ex2_shot1.dat` vs MIT Refrapy GT)\n"
        )
        print(format_markdown_table(real_field_report.picker_rows))
        print(
            f"\n- 1D Refraction Velocities (m/s): {list(real_field_report.layer_velocities_m_s)} | "
            f"Fit RMSE: {real_field_report.refraction_rmse_ms:.2f} ms\n"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "snr_benchmark": [asdict(r) for r in rows],
            "filter_comparison": [asdict(r) for r in filter_rows],
            "ground_roll_benchmark": [asdict(r) for r in gr_rows],
            "sh_ze_benchmark": asdict(sh_report),
            "sample_consistency": asdict(sample_report),
            "real_field": asdict(real_field_report) if real_field_report is not None else None,
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
