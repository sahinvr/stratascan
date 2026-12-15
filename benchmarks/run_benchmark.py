"""Reproducible SNR benchmark comparing classical, physics-filtered, LightGBM, and Hybrid pickers.

Evaluates MAE (ms), RMSE (ms), within-2 ms accuracy, and pick rate on strictly disjoint held-out
synthetic test suites (`seed=42/43/44` vs LightGBM `train_seed=100` / `val_seed=200`) plus bundled
MIT Refrapy real-field shots (`refrapy_ex2_shot1.dat` and `refrapy_ex2_shot10.dat`):
- Suite 1 (`seed=42`): P-wave across 2-5, 5-10, 10-20 dB SNR + Causal vs Zero-Phase filter ablation
- Suite 2 (`seed=43`): P-wave with 8-16x Rayleigh ground roll + scattered seismic coda
- Suite 3 (`seed=44`): Hardened SH shear-wave (15 two-layer + 15 three-layer gathers, faulty traces)
  using the dedicated SH LightGBM model and TBDY 2018 Vs30/ZE verification
- Real-Field (`--real-field`): Multi-shot MIT Refrapy Ex2 SGT ground truth + Human GT vs
  `AIC+Physics` vs `Hybrid+Physics` 1D velocity models (`t0=0` fixed and `t0=auto`)

Usage:
    python benchmarks/run_benchmark.py
    python benchmarks/run_benchmark.py --real-field
    python benchmarks/run_benchmark.py --extra-field-dir data/raw/real_field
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
from stratascan.modeling.refraction import RefractionConfig, fit_refraction_model
from stratascan.modeling.vs30 import VsLayer, compute_vs30, compute_vs30_from_refraction_model
from stratascan.picking.aic import AICConfig, pick_gather_aic
from stratascan.picking.ensemble import EnsembleConfig, pick_gather_ensemble
from stratascan.picking.features import preprocess_dual_phase
from stratascan.picking.ml_picker import (
    LightGBMFirstBreakPicker,
    MLPickerConfig,
    resolve_model_path,
)
from stratascan.picking.physics_filter import PhysicsFilterConfig, filter_picks_physics
from stratascan.picking.sta_lta import STALTAConfig, pick_gather_sta_lta
from stratascan.preprocessing.filters import PreprocessingConfig
from stratascan.standards.tbdy2018 import classify_tbdy2018

SNR_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("2-5 dB", 2.0, 5.0),
    ("5-10 dB", 5.0, 10.0),
    ("10-20 dB", 10.0, 20.0),
)

_DATA_SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"
SAMPLE_SEGY_PATH = _DATA_SAMPLE_DIR / "sample_refraction_24ch.sgy"
REFRAPY_EX2_SHOT1_PATH = _DATA_SAMPLE_DIR / "refrapy_ex2_shot1.dat"
REFRAPY_EX2_SHOT10_PATH = _DATA_SAMPLE_DIR / "refrapy_ex2_shot10.dat"
REFRAPY_EX2_SGT_PATH = _DATA_SAMPLE_DIR / "refrapy_ex2_picks.sgt"

METHODS: tuple[str, ...] = (
    "STA/LTA",
    "STA/LTA+Physics",
    "AIC",
    "AIC+Physics",
    "LightGBM",
    "Hybrid+Physics",
)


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
    """Suite 3 hardened SH shear-wave & TBDY 2018 evaluation summary."""

    n_gathers: int
    n_two_layer: int
    n_three_layer: int
    picker_rows: list[BenchmarkRow]
    vs30_mae_m_s: float
    vs30_max_err_m_s: float
    mean_extrapolated_pct: float
    two_layer_vs30_mae_m_s: float
    two_layer_max_err_m_s: float
    two_layer_extrapolated_pct: float
    three_layer_vs30_mae_m_s: float
    three_layer_max_err_m_s: float
    three_layer_extrapolated_pct: float
    soil_class_accuracy_pct: float
    ze_recall_pct: float
    n_ze_true: int


@dataclass(frozen=True)
class Vs30DeepContrastStressReport:
    """Suite 3B (`seed=45`): 30 m deep-contrast Vs30 stress subtest below refraction depth."""

    n_gathers: int
    mean_resolved_depth_m: float
    mean_extrapolated_pct: float
    vs30_mae_m_s: float
    vs30_max_err_m_s: float
    soil_class_accuracy_pct: float


@dataclass(frozen=True)
class RefractionModelSummary:
    """Compact summary of a fitted 1D refraction velocity model."""

    source: str
    delay_mode: str
    layer_velocities_m_s: tuple[float, ...]
    layer_thicknesses_m: tuple[float, ...]
    rmse_ms: float


@dataclass(frozen=True)
class RealFieldShotReport:
    """Real-field evaluation for a single SEG-2 shot against SGT ground truth."""

    shot_name: str
    file_path: str
    sgt_shot_id: int
    n_traces: int
    n_gt_picks: int
    picker_rows: list[BenchmarkRow]
    refraction_models: list[RefractionModelSummary]


@dataclass(frozen=True)
class RealFieldReport:
    """Combined multi-shot real-field benchmark summary."""

    shots: list[RealFieldShotReport]
    combined_picker_rows: list[BenchmarkRow]


def parse_sgt_picks(sgt_path: Path) -> tuple[dict[int, float], dict[int, dict[int, float]]]:
    """Parse BERT/Refrapy `.sgt` sensor positions and human first-break picks.

    Returns:
        `(sensor_x_by_id, picks_by_shot)` where IDs are 1-based integers.
    """
    lines = [
        raw.strip()
        for raw in sgt_path.read_text(encoding="utf-8").splitlines()
        if raw.strip()
    ]
    n_sensors = int(lines[0].split("#", 1)[0].strip())

    sensor_x_by_id: dict[int, float] = {}
    idx = 1
    sensor_id = 1
    while idx < len(lines) and sensor_id <= n_sensors:
        line = lines[idx]
        idx += 1
        if line.startswith("#"):
            continue
        parts = line.split()
        sensor_x_by_id[sensor_id] = float(parts[0])
        sensor_id += 1

    while idx < len(lines) and lines[idx].startswith("#"):
        idx += 1
    n_measurements = int(lines[idx].split("#", 1)[0].strip())
    idx += 1

    picks_by_shot: dict[int, dict[int, float]] = {}
    parsed = 0
    while idx < len(lines) and parsed < n_measurements:
        line = lines[idx]
        idx += 1
        if line.startswith("#"):
            continue
        shot_s, geo_s, time_s = line.split()[:3]
        shot_id = int(shot_s)
        geo_id = int(geo_s)
        picks_by_shot.setdefault(shot_id, {})[geo_id] = float(time_s)
        parsed += 1

    return sensor_x_by_id, picks_by_shot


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
    """Generate exact held-out P-wave benchmark gathers across the 3 SNR buckets."""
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
    model_path: Path | None = None,
) -> tuple[list[BenchmarkRow], list[FilterComparisonRow]]:
    """Run fair P-wave 6-method SNR benchmark plus Causal vs Zero-Phase filter ablation."""
    p_model = resolve_model_path(model_path, wave_type="P")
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
    sta_cfg = STALTAConfig.for_wave_type("P")
    aic_cfg = AICConfig.for_wave_type("P")
    phys_cfg = PhysicsFilterConfig.for_wave_type("P")
    ml_picker = LightGBMFirstBreakPicker(MLPickerConfig(model_path=p_model, wave_type="P"))
    ens_cfg = EnsembleConfig(
        prep_config=prep_causal_cfg,
        sta_lta_config=sta_cfg,
        aic_config=aic_cfg,
        ml_config=MLPickerConfig(model_path=p_model, wave_type="P"),
        physics_config=phys_cfg,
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
            prep_c, prep_z = preprocess_dual_phase(syn.gather, prep_zp_cfg)
            qc_mask = prep_c.qc.valid_mask
            sta_c = pick_gather_sta_lta(prep_c.gather, config=sta_cfg, valid_mask=qc_mask)
            aic_c = pick_gather_aic(prep_c.gather, config=aic_cfg, valid_mask=qc_mask)
            sta_zp = pick_gather_sta_lta(prep_z.gather, config=sta_cfg, valid_mask=qc_mask)
            aic_zp = pick_gather_aic(prep_z.gather, config=aic_cfg, valid_mask=qc_mask)
            sta_phys = filter_picks_physics(
                syn.gather.offsets_m,
                sta_c.pick_times_s,
                scores=sta_c.scores,
                valid_mask=qc_mask,
                config=phys_cfg,
            )
            aic_phys = filter_picks_physics(
                syn.gather.offsets_m,
                aic_c.pick_times_s,
                scores=aic_c.scores,
                valid_mask=qc_mask,
                config=phys_cfg,
            )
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
                bucket_healthy += 1
                total_healthy_overall += 1
                truth_s = float(syn.first_breaks_s[tr_idx])

                method_preds = (
                    ("STA/LTA", sta_c.valid_mask[tr_idx], sta_c.pick_times_s[tr_idx]),
                    (
                        "STA/LTA+Physics",
                        bool(qc_mask[tr_idx]) and np.isfinite(sta_phys.filtered_times_s[tr_idx]),
                        sta_phys.filtered_times_s[tr_idx],
                    ),
                    ("AIC", aic_c.valid_mask[tr_idx], aic_c.pick_times_s[tr_idx]),
                    (
                        "AIC+Physics",
                        bool(qc_mask[tr_idx]) and np.isfinite(aic_phys.filtered_times_s[tr_idx]),
                        aic_phys.filtered_times_s[tr_idx],
                    ),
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
    """Evaluate all 6 methods (including +Physics ablations) on a synthetic suite."""
    wt = "SH" if wave_type == "SH" else "P"
    sta_cfg = STALTAConfig.for_wave_type(wt)
    aic_cfg = AICConfig.for_wave_type(wt)
    phys_cfg = PhysicsFilterConfig.for_wave_type(wt)
    ml_picker = LightGBMFirstBreakPicker(MLPickerConfig(model_path=model_path, wave_type=wt))
    ens_cfg = EnsembleConfig(
        prep_config=prep_cfg,
        sta_lta_config=sta_cfg,
        aic_config=aic_cfg,
        ml_config=MLPickerConfig(model_path=model_path, wave_type=wt),
        physics_config=phys_cfg,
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
            sta_phys = filter_picks_physics(
                syn.gather.offsets_m,
                sta_res.pick_times_s,
                scores=sta_res.scores,
                valid_mask=qc_mask,
                config=phys_cfg,
            )
            aic_phys = filter_picks_physics(
                syn.gather.offsets_m,
                aic_res.pick_times_s,
                scores=aic_res.scores,
                valid_mask=qc_mask,
                config=phys_cfg,
            )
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
                    (
                        "STA/LTA+Physics",
                        bool(qc_mask[tr_idx]) and np.isfinite(sta_phys.filtered_times_s[tr_idx]),
                        sta_phys.filtered_times_s[tr_idx],
                    ),
                    ("AIC", aic_res.valid_mask[tr_idx], aic_res.pick_times_s[tr_idx]),
                    (
                        "AIC+Physics",
                        bool(qc_mask[tr_idx]) and np.isfinite(aic_phys.filtered_times_s[tr_idx]),
                        aic_phys.filtered_times_s[tr_idx],
                    ),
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
            rows.append(_evaluate_errors(bucket_label, method, b_errs[method], b_healthy))
    if len(suite) > 1:
        for method in METHODS:
            rows.append(_evaluate_errors("Overall", method, all_errors[method], total_healthy))
    return rows


def run_ground_roll_benchmark(
    *,
    n_gathers: int = 12,
    n_traces: int = 24,
    seed: int = 43,
    model_path: Path | None = None,
) -> list[BenchmarkRow]:
    """Suite 2 (`seed=43`): P-wave gathers with 8-16x Rayleigh ground roll + scattered coda."""
    p_model = resolve_model_path(model_path, wave_type="P")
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
                    add_coda=True,
                    coda_amp_ratio=0.20,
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
        [("Ground-Roll (8-16x + Coda)", gathers)],
        prep_cfg=prep_cfg,
        wave_type="P",
        model_path=p_model,
    )


def run_sh_ze_benchmark(
    *,
    n_gathers: int = 30,
    n_traces: int = 24,
    seed: int = 44,
    model_path: Path | None = None,
) -> SHClassificationReport:
    """Suite 3 (`seed=44`): Hardened SH suite (15 2-layer + 15 3-layer gathers, faulty traces)."""
    sh_model = resolve_model_path(model_path, wave_type="SH")
    rng = np.random.default_rng(seed)
    n_two_layer = n_gathers // 2
    n_three_layer = n_gathers - n_two_layer
    gathers: list[SyntheticGather] = []
    true_models: list[LayerModel] = []

    for g_idx in range(n_gathers):
        is_three_layer = g_idx >= n_two_layer
        is_ze_target = (g_idx % 2) == 0
        if not is_three_layer:
            if is_ze_target:
                vs1 = float(rng.uniform(85.0, 145.0))
                vs2 = vs1 + float(rng.uniform(45.0, 110.0))
            else:
                vs1 = float(rng.uniform(170.0, 290.0))
                vs2 = vs1 + float(rng.uniform(100.0, 220.0))
            h1 = float(rng.uniform(5.0, 12.0))
            model = LayerModel(velocities_m_s=(vs1, vs2), thicknesses_m=(h1,))
            spacing = 2.0
        else:
            if is_ze_target:
                vs1 = float(rng.uniform(95.0, 140.0))
                vs2 = vs1 + float(rng.uniform(40.0, 85.0))
                vs3 = vs2 + float(rng.uniform(120.0, 240.0))
            else:
                vs1 = float(rng.uniform(170.0, 240.0))
                vs2 = vs1 + float(rng.uniform(90.0, 160.0))
                vs3 = vs2 + float(rng.uniform(160.0, 280.0))
            h1 = float(rng.uniform(3.5, 6.5))
            # 3-layer deep contrast spanning 14-22 m total thickness
            h2 = float(rng.uniform(14.0, 22.0)) - h1
            model = LayerModel(velocities_m_s=(vs1, vs2, vs3), thicknesses_m=(h1, h2))
            spacing = 3.5

        true_models.append(model)
        offsets_preview = 2.0 + np.arange(n_traces, dtype=np.float64) * spacing
        delay = float(rng.uniform(0.0, 0.010))
        fb_prev, _ = compute_refraction_first_breaks(offsets_preview, model, trigger_delay_s=delay)
        rec_len = max(0.50, min(1.50, float(np.max(fb_prev)) / 0.78))
        pol = -1 if g_idx % 2 == 1 else 1
        gathers.append(
            generate_synthetic_gather(
                SyntheticConfig(
                    n_traces=n_traces,
                    near_offset_m=2.0,
                    receiver_spacing_m=spacing,
                    sampling_rate_hz=2000.0,
                    record_length_s=rec_len,
                    layer_model=model,
                    wavelet_type="minimum_phase" if g_idx % 2 == 0 else "ricker",
                    dominant_freq_hz=float(rng.uniform(15.0, 45.0)),
                    polarity=pol,
                    snr_db=float(np.linspace(4.0, 20.0, num=n_gathers)[g_idx]),
                    add_mains_hum=True,
                    mains_freq_hz=50.0,
                    mains_hum_ratio=0.10,
                    add_coda=True,
                    coda_amp_ratio=0.18,
                    apply_far_offset_attenuation=True,
                    dead_trace_probability=0.04,
                    corrupted_trace_probability=0.04,
                    trigger_delay_s=delay,
                    seed=int(seed * 100 + g_idx),
                )
            )
        )

    prep_cfg = PreprocessingConfig.for_wave_type("SH")
    picker_rows = _collect_picker_suite_rows(
        [("SH Wave (2L+3L, Faulty)", gathers)],
        prep_cfg=prep_cfg,
        wave_type="SH",
        model_path=sh_model,
    )

    ml_picker = LightGBMFirstBreakPicker(MLPickerConfig(model_path=sh_model, wave_type="SH"))
    ens_cfg = EnsembleConfig(
        prep_config=prep_cfg,
        sta_lta_config=STALTAConfig.for_wave_type("SH"),
        aic_config=AICConfig.for_wave_type("SH"),
        ml_config=MLPickerConfig(model_path=sh_model, wave_type="SH"),
        physics_config=PhysicsFilterConfig.for_wave_type("SH"),
        wave_type="SH",
    )

    vs30_errs_2l: list[float] = []
    vs30_errs_3l: list[float] = []
    extrap_pct_2l: list[float] = []
    extrap_pct_3l: list[float] = []
    exact_matches = 0
    ze_true = 0
    ze_recalled = 0

    for g_idx, (syn, model) in enumerate(zip(gathers, true_models, strict=True)):
        true_layers = [
            VsLayer(thickness_m=model.thicknesses_m[i], vs_m_s=model.velocities_m_s[i])
            for i in range(len(model.thicknesses_m))
        ] + [VsLayer(thickness_m=None, vs_m_s=model.velocities_m_s[-1])]
        true_vs30 = compute_vs30(true_layers).vs30_m_s
        true_cls = classify_tbdy2018(true_vs30).soil_class.value

        ens_res = pick_gather_ensemble(syn.gather, config=ens_cfg, ml_picker=ml_picker)
        ref = fit_refraction_model(
            syn.gather.offsets_m,
            ens_res.pick_times_s,
            wave_type="SH",
            valid_mask=ens_res.valid_mask,
        )
        vs30_res = compute_vs30_from_refraction_model(ref)
        pred_vs30 = vs30_res.vs30_m_s
        pred_cls = classify_tbdy2018(pred_vs30).soil_class.value
        extrap_pct = 100.0 * vs30_res.extrapolated_thickness_m / vs30_res.target_depth_m
        err = abs(pred_vs30 - true_vs30)

        if g_idx < n_two_layer:
            vs30_errs_2l.append(err)
            extrap_pct_2l.append(extrap_pct)
        else:
            vs30_errs_3l.append(err)
            extrap_pct_3l.append(extrap_pct)

        if pred_cls == true_cls:
            exact_matches += 1
        if true_cls == "ZE":
            ze_true += 1
            if pred_cls == "ZE":
                ze_recalled += 1

    all_errs = vs30_errs_2l + vs30_errs_3l
    all_extrap = extrap_pct_2l + extrap_pct_3l
    return SHClassificationReport(
        n_gathers=n_gathers,
        n_two_layer=n_two_layer,
        n_three_layer=n_three_layer,
        picker_rows=picker_rows,
        vs30_mae_m_s=float(np.mean(all_errs)),
        vs30_max_err_m_s=float(np.max(all_errs)),
        mean_extrapolated_pct=float(np.mean(all_extrap)),
        two_layer_vs30_mae_m_s=float(np.mean(vs30_errs_2l)) if vs30_errs_2l else 0.0,
        two_layer_max_err_m_s=float(np.max(vs30_errs_2l)) if vs30_errs_2l else 0.0,
        two_layer_extrapolated_pct=float(np.mean(extrap_pct_2l)) if extrap_pct_2l else 0.0,
        three_layer_vs30_mae_m_s=float(np.mean(vs30_errs_3l)) if vs30_errs_3l else 0.0,
        three_layer_max_err_m_s=float(np.max(vs30_errs_3l)) if vs30_errs_3l else 0.0,
        three_layer_extrapolated_pct=float(np.mean(extrap_pct_3l)) if extrap_pct_3l else 0.0,
        soil_class_accuracy_pct=100.0 * exact_matches / n_gathers,
        ze_recall_pct=(100.0 * ze_recalled / ze_true) if ze_true > 0 else 100.0,
        n_ze_true=ze_true,
    )


def run_vs30_deep_contrast_stress(
    *,
    n_gathers: int = 20,
    n_traces: int = 24,
    seed: int = 45,
    model_path: Path | None = None,
) -> Vs30DeepContrastStressReport:
    """Suite 3B (`seed=45`): True 30 m profile with unresolved velocity jump at 16–26 m."""
    sh_model = resolve_model_path(model_path, wave_type="SH")
    rng = np.random.default_rng(seed)
    prep_cfg = PreprocessingConfig.for_wave_type("SH")
    ml_picker = LightGBMFirstBreakPicker(MLPickerConfig(model_path=sh_model, wave_type="SH"))
    ens_cfg = EnsembleConfig(
        prep_config=prep_cfg,
        sta_lta_config=STALTAConfig.for_wave_type("SH"),
        aic_config=AICConfig.for_wave_type("SH"),
        ml_config=MLPickerConfig(model_path=sh_model, wave_type="SH"),
        physics_config=PhysicsFilterConfig.for_wave_type("SH"),
        wave_type="SH",
    )

    errs: list[float] = []
    resolved_depths: list[float] = []
    extrap_pcts: list[float] = []
    cls_matches = 0

    for g_idx in range(n_gathers):
        vs1 = float(rng.uniform(140.0, 220.0))
        vs2 = vs1 + float(rng.uniform(90.0, 160.0))
        vs3 = vs2 + float(rng.uniform(90.0, 170.0))
        # Unresolved deep bedrock velocity jump starting at 16-26 m below standard ~12 m survey
        vs4_deep = float(rng.uniform(780.0, 1250.0))
        h1 = float(rng.uniform(3.5, 5.5))
        h2 = float(rng.uniform(5.5, 8.5))
        deep_iface = float(rng.uniform(16.0, 26.0))
        h3 = max(4.0, deep_iface - h1 - h2)

        # Synthetic gather observes the 3 shallow interfaces (48 m spread) while truth has 4 layers
        shallow_obs_model = LayerModel(velocities_m_s=(vs1, vs2, vs3), thicknesses_m=(h1, h2))
        offsets_preview = 2.0 + np.arange(n_traces, dtype=np.float64) * 2.0
        fb_prev, _ = compute_refraction_first_breaks(
            offsets_preview, shallow_obs_model, trigger_delay_s=0.0
        )
        rec_len = max(0.50, min(1.20, float(np.max(fb_prev)) / 0.75))
        syn = generate_synthetic_gather(
            SyntheticConfig(
                n_traces=n_traces,
                near_offset_m=2.0,
                receiver_spacing_m=2.0,
                sampling_rate_hz=2000.0,
                record_length_s=rec_len,
                layer_model=shallow_obs_model,
                wavelet_type="minimum_phase" if g_idx % 2 == 0 else "ricker",
                dominant_freq_hz=float(rng.uniform(18.0, 40.0)),
                snr_db=float(rng.uniform(8.0, 18.0)),
                add_mains_hum=True,
                mains_freq_hz=50.0,
                mains_hum_ratio=0.10,
                add_coda=True,
                coda_amp_ratio=0.15,
                apply_far_offset_attenuation=True,
                trigger_delay_s=0.0,
                seed=int(seed * 100 + g_idx),
            )
        )

        true_30m_layers = [
            VsLayer(thickness_m=h1, vs_m_s=vs1),
            VsLayer(thickness_m=h2, vs_m_s=vs2),
            VsLayer(thickness_m=h3, vs_m_s=vs3),
            VsLayer(thickness_m=None, vs_m_s=vs4_deep),
        ]
        true_vs30 = compute_vs30(true_30m_layers).vs30_m_s
        true_cls = classify_tbdy2018(true_vs30).soil_class.value

        ens_res = pick_gather_ensemble(syn.gather, config=ens_cfg, ml_picker=ml_picker)
        ref = fit_refraction_model(
            syn.gather.offsets_m,
            ens_res.pick_times_s,
            wave_type="SH",
            valid_mask=ens_res.valid_mask,
        )
        vs30_res = compute_vs30_from_refraction_model(ref)
        pred_cls = classify_tbdy2018(vs30_res.vs30_m_s).soil_class.value
        errs.append(abs(vs30_res.vs30_m_s - true_vs30))
        resolved_depths.append(vs30_res.resolved_depth_m)
        extrap_pcts.append(100.0 * vs30_res.extrapolated_thickness_m / vs30_res.target_depth_m)
        if pred_cls == true_cls:
            cls_matches += 1

    return Vs30DeepContrastStressReport(
        n_gathers=n_gathers,
        mean_resolved_depth_m=float(np.mean(resolved_depths)),
        mean_extrapolated_pct=float(np.mean(extrap_pcts)),
        vs30_mae_m_s=float(np.mean(errs)),
        vs30_max_err_m_s=float(np.max(errs)),
        soil_class_accuracy_pct=100.0 * cls_matches / n_gathers,
    )


def _fit_summary(
    source: str,
    delay_mode: str,
    offsets_m: np.ndarray,
    picks_s: np.ndarray,
    valid_mask: np.ndarray,
    trigger_delay_s: float | None,
) -> RefractionModelSummary:
    ref = fit_refraction_model(
        offsets_m,
        picks_s,
        wave_type="P",
        valid_mask=valid_mask,
        config=RefractionConfig(trigger_delay_s=trigger_delay_s),
    )
    return RefractionModelSummary(
        source=source,
        delay_mode=delay_mode,
        layer_velocities_m_s=tuple(round(layer.velocity_m_s, 1) for layer in ref.layers),
        layer_thicknesses_m=tuple(
            round(layer.thickness_m, 2) for layer in ref.layers if layer.thickness_m is not None
        ),
        rmse_ms=round(float(ref.rmse_ms), 2),
    )


def run_real_field_benchmark(
    *,
    sgt_path: Path = REFRAPY_EX2_SGT_PATH,
    model_path: Path | None = None,
) -> RealFieldReport:
    """Evaluate all 6 pickers + 1D velocity models on MIT Refrapy Ex2 shot1 & shot10 vs SGT GT."""
    p_model = resolve_model_path(model_path, wave_type="P")
    sensor_x_by_id, picks_by_shot = parse_sgt_picks(sgt_path)

    shot_specs: tuple[tuple[str, Path, int], ...] = (
        ("Shot 1 (End-On)", REFRAPY_EX2_SHOT1_PATH, 1),
        ("Shot 10 (Split-Spread)", REFRAPY_EX2_SHOT10_PATH, 54),
    )

    prep_cfg = PreprocessingConfig(notch_freq_hz=50.0, zero_phase=False)
    sta_cfg = STALTAConfig.for_wave_type("P")
    aic_cfg = AICConfig.for_wave_type("P")
    phys_cfg = PhysicsFilterConfig.for_wave_type("P")
    ml_picker = LightGBMFirstBreakPicker(MLPickerConfig(model_path=p_model, wave_type="P"))
    ens_cfg = EnsembleConfig(
        prep_config=prep_cfg,
        sta_lta_config=sta_cfg,
        aic_config=aic_cfg,
        ml_config=MLPickerConfig(model_path=p_model, wave_type="P"),
        physics_config=phys_cfg,
        wave_type="P",
    )

    shot_reports: list[RealFieldShotReport] = []
    combined_errs: dict[str, list[float]] = {m: [] for m in METHODS}
    combined_gt_count = 0

    for shot_name, field_path, shot_id in shot_specs:
        gather = read_seismic_file(field_path)
        shot_x = sensor_x_by_id[shot_id]
        raw_shot_picks = picks_by_shot[shot_id]

        # Align SGT geophone picks using signed position when headers permit, else |offset|
        gt_times_s = np.full(gather.n_traces, np.nan, dtype=np.float64)
        gt_mask = np.zeros(gather.n_traces, dtype=np.bool_)
        has_signed = len(gather.trace_metadata) == gather.n_traces
        signed_coords = (
            np.array(
                [
                    float(m.receiver_x_m - m.source_x_m)
                    if (m.receiver_x_m is not None and m.source_x_m is not None)
                    else float("nan")
                    for m in gather.trace_metadata
                ],
                dtype=np.float64,
            )
            if has_signed
            else np.array([], dtype=np.float64)
        )
        use_signed = (
            signed_coords.size == gather.n_traces
            and bool(np.all(np.isfinite(signed_coords)))
            and np.unique(np.round(signed_coords, 4)).size == gather.n_traces
        )
        for geo_id, pick_s in raw_shot_picks.items():
            if use_signed:
                expected_pos = sensor_x_by_id[geo_id] - shot_x
                diffs = np.abs(signed_coords - expected_pos)
            else:
                expected_pos = abs(sensor_x_by_id[geo_id] - shot_x)
                diffs = np.abs(gather.offsets_m - expected_pos)
            tr_idx = int(np.argmin(diffs))
            if diffs[tr_idx] <= 0.25 and not gt_mask[tr_idx]:
                gt_times_s[tr_idx] = pick_s
                gt_mask[tr_idx] = True

        n_gt = int(np.sum(gt_mask))
        combined_gt_count += n_gt

        prep_c, prep_z = preprocess_dual_phase(gather, prep_cfg)
        qc_mask = prep_c.qc.valid_mask
        sta_res = pick_gather_sta_lta(prep_c.gather, config=sta_cfg, valid_mask=qc_mask)
        aic_res = pick_gather_aic(prep_c.gather, config=aic_cfg, valid_mask=qc_mask)
        sta_phys = filter_picks_physics(
            gather.offsets_m,
            sta_res.pick_times_s,
            scores=sta_res.scores,
            valid_mask=qc_mask,
            config=phys_cfg,
        )
        aic_phys = filter_picks_physics(
            gather.offsets_m,
            aic_res.pick_times_s,
            scores=aic_res.scores,
            valid_mask=qc_mask,
            config=phys_cfg,
        )
        ml_res = ml_picker.pick_gather(
            gather,
            prep_causal=prep_c,
            prep_zero_phase=prep_z,
            valid_mask=qc_mask,
        )
        ens_res = pick_gather_ensemble(gather, config=ens_cfg, ml_picker=ml_picker)

        shot_errs: dict[str, list[float]] = {m: [] for m in METHODS}
        for i in range(gather.n_traces):
            if not gt_mask[i]:
                continue
            truth_s = float(gt_times_s[i])
            preds = (
                ("STA/LTA", sta_res.valid_mask[i], sta_res.pick_times_s[i]),
                (
                    "STA/LTA+Physics",
                    bool(qc_mask[i]) and np.isfinite(sta_phys.filtered_times_s[i]),
                    sta_phys.filtered_times_s[i],
                ),
                ("AIC", aic_res.valid_mask[i], aic_res.pick_times_s[i]),
                (
                    "AIC+Physics",
                    bool(qc_mask[i]) and np.isfinite(aic_phys.filtered_times_s[i]),
                    aic_phys.filtered_times_s[i],
                ),
                ("LightGBM", ml_res.picks.valid_mask[i], ml_res.picks.pick_times_s[i]),
                ("Hybrid+Physics", ens_res.valid_mask[i], ens_res.pick_times_s[i]),
            )
            for name, ok, pred_t in preds:
                if bool(ok) and np.isfinite(pred_t):
                    err_ms = (float(pred_t) - truth_s) * 1000.0
                    shot_errs[name].append(err_ms)
                    combined_errs[name].append(err_ms)

        picker_rows = [
            _evaluate_errors(shot_name, m, shot_errs[m], n_gt) for m in METHODS
        ]
        aic_phys_valid = qc_mask & np.isfinite(aic_phys.filtered_times_s)

        models: list[RefractionModelSummary] = []
        for delay_label, delay_val in (("t0=0", 0.0), ("t0=auto", None)):
            models.append(
                _fit_summary(
                    "Human GT", delay_label, gather.offsets_m, gt_times_s, gt_mask, delay_val
                )
            )
            models.append(
                _fit_summary(
                    "AIC+Physics",
                    delay_label,
                    gather.offsets_m,
                    aic_phys.filtered_times_s,
                    aic_phys_valid,
                    delay_val,
                )
            )
            models.append(
                _fit_summary(
                    "Hybrid+Physics",
                    delay_label,
                    gather.offsets_m,
                    ens_res.pick_times_s,
                    ens_res.valid_mask,
                    delay_val,
                )
            )

        shot_reports.append(
            RealFieldShotReport(
                shot_name=shot_name,
                file_path=str(field_path),
                sgt_shot_id=shot_id,
                n_traces=gather.n_traces,
                n_gt_picks=n_gt,
                picker_rows=picker_rows,
                refraction_models=models,
            )
        )

    combined_rows = [
        _evaluate_errors("Combined (Ex2 Shot1+10)", m, combined_errs[m], combined_gt_count)
        for m in METHODS
    ]
    return RealFieldReport(shots=shot_reports, combined_picker_rows=combined_rows)


def run_sample_consistency_check(
    sample_path: Path = SAMPLE_SEGY_PATH,
    model_path: Path | None = None,
) -> SampleConsistencyReport:
    """Run end-to-end Hybrid+Physics consistency check on bundled sample SEG-Y file."""
    p_model = resolve_model_path(model_path, wave_type="P")
    gather = read_seismic_file(sample_path)
    picker = LightGBMFirstBreakPicker(MLPickerConfig(model_path=p_model, wave_type="P"))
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


def _run_extra_field_dir(extra_dir: Path, p_model: Path) -> list[str]:
    """Run non-GT sanity check on optional external field records in a local directory."""
    if not extra_dir.exists() or not extra_dir.is_dir():
        return [f"- Extra field dir not found: `{extra_dir}`"]
    files = sorted(
        p for p in extra_dir.iterdir() if p.suffix.lower() in {".dat", ".sgy", ".segy", ".sg2"}
    )
    if not files:
        return [f"- No seismic files found in `{extra_dir}`"]

    picker = LightGBMFirstBreakPicker(MLPickerConfig(model_path=p_model, wave_type="P"))
    lines: list[str] = []
    for path in files:
        gather = read_seismic_file(path)
        res = pick_gather_ensemble(gather, ml_picker=picker)
        ref = fit_refraction_model(
            gather.offsets_m, res.pick_times_s, wave_type="P", valid_mask=res.valid_mask
        )
        vels = [round(layer.velocity_m_s, 1) for layer in ref.layers]
        lines.append(
            f"- `{path.name}`: traces={gather.n_traces}, picked={res.n_picked}, "
            f"1D_vels={vels} m/s, fit_RMSE={ref.rmse_ms:.2f} ms"
        )
    return lines


def format_markdown_table(rows: list[BenchmarkRow]) -> str:
    """Format SNR benchmark rows as a GitHub-flavored Markdown table."""
    header = (
        "| Suite / Bucket | Method | Traces | MAE (ms) | RMSE (ms) "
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


def format_refraction_models_table(models: list[RefractionModelSummary]) -> str:
    """Format side-by-side 1D refraction model comparisons as Markdown."""
    header = (
        "| Delay Mode | Source | Velocities (m/s) | Thicknesses (m) | Fit RMSE (ms) |"
    )
    lines = [
        header,
        "| :--- | :--- | :--- | :--- | ---: |",
    ]
    for m in models:
        lines.append(
            f"| {m.delay_mode} | {m.source} | {list(m.layer_velocities_m_s)} | "
            f"{list(m.layer_thicknesses_m)} | {m.rmse_ms:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for reproducible StrataScan v0.2.0 benchmark verification."""
    parser = argparse.ArgumentParser(
        description="Benchmark STA/LTA, AIC, +Physics ablations, LightGBM, and Hybrid+Physics."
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
        help="Master random seed for Suite 1 reproduction (default: 42).",
    )
    parser.add_argument(
        "--p-model-path",
        type=Path,
        default=None,
        help="Optional override path for trained P-wave LightGBM model.",
    )
    parser.add_argument(
        "--sh-model-path",
        type=Path,
        default=None,
        help="Optional override path for trained SH-wave LightGBM model.",
    )
    parser.add_argument(
        "--real-field",
        action="store_true",
        help="Also benchmark against bundled MIT Refrapy Ex2 Shot 1 & Shot 10 SGT GT picks.",
    )
    parser.add_argument(
        "--extra-field-dir",
        type=Path,
        default=None,
        help="Optional local directory of unbundled field files (e.g. data/raw/real_field).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write JSON benchmark metrics.",
    )
    args = parser.parse_args()

    configure_logging(level="WARNING", log_format="console")
    p_model = resolve_model_path(args.p_model_path, wave_type="P")
    sh_model = resolve_model_path(args.sh_model_path, wave_type="SH")

    rows, filter_rows = run_benchmark(
        gathers_per_bucket=args.gathers_per_bucket,
        seed=args.seed,
        model_path=p_model,
    )
    gr_rows = run_ground_roll_benchmark(
        n_gathers=args.gathers_per_bucket,
        model_path=p_model,
    )
    sh_report = run_sh_ze_benchmark(model_path=sh_model)
    sh_stress = run_vs30_deep_contrast_stress(model_path=sh_model)
    sample_report = run_sample_consistency_check(model_path=p_model)
    real_field_report = (
        run_real_field_benchmark(model_path=p_model) if args.real_field else None
    )
    extra_lines = (
        _run_extra_field_dir(args.extra_field_dir, p_model)
        if args.extra_field_dir is not None
        else []
    )

    print(
        f"\nStrataScan v0.3.0 Fair Benchmark "
        f"(gathers/bucket={args.gathers_per_bucket}, test_seed={args.seed}, "
        f"p_model={p_model.name}, sh_model={sh_model.name})\n"
    )
    print("### 1. Suite 1 (seed=42): Fair P-Wave 6-Method Comparison\n")
    print(format_markdown_table(rows))
    print(
        "\n### 2. Causal (`zero_phase=False`) vs Zero-Phase (`zero_phase=True`) Filter Ablation\n"
    )
    print(format_filter_comparison_table(filter_rows))
    print("\n### 3. Suite 2 (seed=43): P-Wave with 8-16x Rayleigh Ground Roll + Coda\n")
    print(format_markdown_table(gr_rows))
    print("\n### 4. Suite 3A (seed=44): Hardened SH Shear-Wave & TBDY 2018 Verification\n")
    print(format_markdown_table(sh_report.picker_rows))
    print(
        f"\n- SH Gathers: {sh_report.n_gathers} "
        f"({sh_report.n_two_layer} 2L + {sh_report.n_three_layer} 3L; "
        f"ZE true={sh_report.n_ze_true})"
        f"\n- Overall Vs30 MAE: {sh_report.vs30_mae_m_s:.1f} m/s "
        f"(max={sh_report.vs30_max_err_m_s:.1f} m/s, "
        f"mean_extrap={sh_report.mean_extrapolated_pct:.1f}%)"
        f"\n- 2-Layer Subset: MAE={sh_report.two_layer_vs30_mae_m_s:.1f} m/s, "
        f"max={sh_report.two_layer_max_err_m_s:.1f} m/s, "
        f"mean_extrap={sh_report.two_layer_extrapolated_pct:.1f}%"
        f"\n- 3-Layer Subset: MAE={sh_report.three_layer_vs30_mae_m_s:.1f} m/s, "
        f"max={sh_report.three_layer_max_err_m_s:.1f} m/s, "
        f"mean_extrap={sh_report.three_layer_extrapolated_pct:.1f}%"
        f"\n- Soil Class Accuracy: {sh_report.soil_class_accuracy_pct:.1f}% | "
        f"ZE Recall: {sh_report.ze_recall_pct:.1f}%"
    )
    print(
        "\n#### Suite 3B (seed=45): Deep-Contrast Vs30 Extrapolation Stress Test "
        "(Unresolved 16-26 m Bedrock)\n"
        f"- Gathers: {sh_stress.n_gathers} | Mean Resolved Depth: "
        f"{sh_stress.mean_resolved_depth_m:.1f} m "
        f"(mean_extrap={sh_stress.mean_extrapolated_pct:.1f}%)\n"
        f"- Extrapolated Vs30 MAE vs True 30 m Profile: {sh_stress.vs30_mae_m_s:.1f} m/s "
        f"(max={sh_stress.vs30_max_err_m_s:.1f} m/s)\n"
        f"- Soil Class Agreement: {sh_stress.soil_class_accuracy_pct:.1f}%"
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
            "### 6. Real-Field Evaluation (`refrapy_ex2_shot1.dat` & `shot10.dat` vs MIT SGT GT)\n"
        )
        print("#### Combined Multi-Shot Summary (45 GT Traces)\n")
        print(format_markdown_table(real_field_report.combined_picker_rows))
        for shot in real_field_report.shots:
            print(
                f"\n#### {shot.shot_name} (`{Path(shot.file_path).name}`, "
                f"GT={shot.n_gt_picks}/{shot.n_traces})\n"
            )
            print(format_markdown_table(shot.picker_rows))
            print("\n" + format_refraction_models_table(shot.refraction_models))
        print()

    if extra_lines:
        print("### 7. Extra Local Field Records\n")
        for line in extra_lines:
            print(line)
        print()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "snr_benchmark": [asdict(r) for r in rows],
            "filter_comparison": [asdict(r) for r in filter_rows],
            "ground_roll_benchmark": [asdict(r) for r in gr_rows],
            "sh_ze_benchmark": asdict(sh_report),
            "vs30_deep_contrast_stress": asdict(sh_stress),
            "sample_consistency": asdict(sample_report),
            "real_field": asdict(real_field_report) if real_field_report is not None else None,
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
