"""Lightweight LightGBM first-break picker trained on leakage-free synthetic data.

Uses native LightGBM text model serialization (`.txt`, <5 MB, zero pickle risk) and
dual-phase (`zero_phase=False` + `zero_phase=True`) sliding-window features.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from stratascan.io.reader import SeismicGather
from stratascan.io.synthetic import (
    LayerModel,
    SyntheticConfig,
    WaveletType,
    compute_refraction_first_breaks,
    generate_synthetic_gather,
)
from stratascan.logging import get_logger
from stratascan.modeling.refraction import WaveType
from stratascan.picking.base import PickResult
from stratascan.picking.features import (
    FEATURE_NAMES,
    N_FEATURES,
    extract_trace_features,
    preprocess_dual_phase,
)
from stratascan.preprocessing.filters import PreprocessedGather, PreprocessingConfig

if TYPE_CHECKING:
    import lightgbm as lgb

logger = get_logger(__name__)


def _import_lightgbm() -> Any:
    """Import `lightgbm` lazily so core picking/UI installs work without ML dependencies."""
    try:
        import lightgbm as lgb_mod
    except ImportError as exc:
        raise ImportError(
            "LightGBM is required for ML first-break picking. "
            "Install optional ML dependencies via `pip install 'stratascan[ml]'`."
        ) from exc
    return lgb_mod

DEFAULT_MODEL_FILENAME_P = "first_break_lgbm_p.txt"
DEFAULT_MODEL_FILENAME_SH = "first_break_lgbm_sh.txt"
DEFAULT_MODEL_FILENAME = DEFAULT_MODEL_FILENAME_P
_MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
DEFAULT_MODEL_PATH = _MODELS_DIR / DEFAULT_MODEL_FILENAME_P
MAX_MODEL_SIZE_BYTES = 5 * 1024 * 1024


def model_filename_for_wave_type(wave_type: WaveType = "P") -> str:
    """Return the native LightGBM model filename for `'P'` or `'SH'` picking."""
    if wave_type == "SH":
        return DEFAULT_MODEL_FILENAME_SH
    if wave_type == "P":
        return DEFAULT_MODEL_FILENAME_P
    raise ValueError(f"Unsupported wave_type '{wave_type}'. Expected 'P' or 'SH'.")


def resolve_model_path(
    explicit_path: Path | None = None,
    models_dir: Path | None = None,
    *,
    wave_type: WaveType = "P",
) -> Path:
    """Resolve LightGBM model path across explicit, configured, repo, and wheel-asset locations.

    Priority order:
    1. `explicit_path` (when provided)
    2. `models_dir / <filename>` (when `models_dir` is given and file exists)
    3. `Path.cwd() / "models" / <filename>` and repo `models / <filename>`
    4. Wheel-bundled `stratascan.assets` resource (`importlib.resources`)
    5. Fallback path (`models_dir / <filename>` if given, else repo `models / <filename>`)
    """
    filename = model_filename_for_wave_type(wave_type)
    repo_default = _MODELS_DIR / filename

    if explicit_path is not None:
        return Path(explicit_path)

    if models_dir is not None:
        candidate = Path(models_dir) / filename
        if candidate.is_file():
            return candidate

    for candidate in (
        Path.cwd() / "models" / filename,
        repo_default,
    ):
        if candidate.is_file():
            return candidate

    try:
        asset = resources.files("stratascan.assets").joinpath(filename)
        if asset.is_file():
            return Path(str(asset))
    except (ModuleNotFoundError, FileNotFoundError, TypeError):
        pass

    if models_dir is not None:
        return Path(models_dir) / filename
    return repo_default

# Reserved benchmark seed range to guard against accidental train/test leakage
RESERVED_BENCHMARK_SEEDS: frozenset[int] = frozenset({42, 43, 44, 45})


@dataclass(frozen=True)
class MLPickerConfig:
    """Inference configuration for the LightGBM first-break picker."""

    model_path: Path | None = None
    wave_type: WaveType = "P"
    smooth_sigma_s: float = 0.0005
    smooth_sigma_samples: float | None = None
    min_pick_time_s: float = 0.0025
    onset_prob_threshold: float = 0.35
    onset_peak_window_s: float = 0.012
    search_window_s: tuple[float, float] | None = None

    def sigma_samples_for_fs(self, sampling_rate_hz: float) -> float:
        """Convert smoothing width to samples while preserving explicit sample overrides."""
        if self.smooth_sigma_samples is not None:
            return float(self.smooth_sigma_samples)
        return max(0.5, float(self.smooth_sigma_s) * float(sampling_rate_hz))


@dataclass(frozen=True)
class MLPickResult:
    """LightGBM picker output including full per-trace onset probability curves."""

    picks: PickResult
    probabilities: NDArray[np.float64]


@dataclass(frozen=True)
class TrainingConfig:
    """Leakage-free training configuration for LightGBM first-break picker."""

    wave_type: WaveType = "P"
    train_seed: int = 100
    val_seed: int = 200
    n_train_gathers: int = 90
    n_val_gathers: int = 24
    n_traces_per_gather: int = 24
    snr_range_db: tuple[float, float] = (1.5, 25.0)
    num_boost_round: int = 260
    learning_rate: float = 0.05
    num_leaves: int = 31
    max_depth: int = 6
    min_data_in_leaf: int = 40
    early_stopping_rounds: int = 25
    output_model_path: Path | None = None

    @property
    def resolved_output_path(self) -> Path:
        """Destination `.txt` model path respecting `wave_type` when `output_model_path` is None."""
        if self.output_model_path is not None:
            return Path(self.output_model_path)
        return _MODELS_DIR / model_filename_for_wave_type(self.wave_type)

    def __post_init__(self) -> None:
        if self.wave_type not in ("P", "SH"):
            raise ValueError(f"Unsupported wave_type '{self.wave_type}'. Expected 'P' or 'SH'.")
        if self.train_seed == self.val_seed:
            raise ValueError("train_seed and val_seed must be strictly different.")
        if self.train_seed in RESERVED_BENCHMARK_SEEDS or self.val_seed in RESERVED_BENCHMARK_SEEDS:
            raise ValueError(
                f"train_seed ({self.train_seed}) and val_seed ({self.val_seed}) must not "
                f"overlap reserved benchmark seeds {sorted(RESERVED_BENCHMARK_SEEDS)}."
            )
        if self.n_train_gathers < 2 or self.n_val_gathers < 1:
            raise ValueError("n_train_gathers must be >= 2 and n_val_gathers must be >= 1.")


@dataclass(frozen=True)
class TrainingSummary:
    """Metrics and artifact metadata from LightGBM picker training."""

    model_path: str
    meta_path: str
    model_size_bytes: int
    train_seed: int
    val_seed: int
    n_train_samples: int
    n_val_samples: int
    best_iteration: int
    val_mae_ms: float
    val_rmse_ms: float
    val_within_2ms_pct: float
    feature_names: tuple[str, ...]


def _select_first_onset_idx(
    probs: NDArray[np.float64],
    lo: int,
    hi: int,
    sampling_rate_hz: float,
    cfg: MLPickerConfig,
) -> int:
    """Pick the FIRST high-probability onset peak (preventing jumps to later ground roll)."""
    window = probs[lo:hi]
    max_p = float(np.max(window))
    eff_thresh = min(0.45, max(cfg.onset_prob_threshold, 0.50 * max_p))
    above = np.flatnonzero(window >= eff_thresh)
    if above.size > 0:
        first_cross = int(above[0])
        peak_span = max(int(round(cfg.onset_peak_window_s * sampling_rate_hz)), 3)
        local_end = min(window.size, first_cross + peak_span + 1)
        return lo + first_cross + int(np.argmax(window[first_cross:local_end]))
    return lo + int(np.argmax(window))


def _smooth_probabilities(probs: NDArray[np.float64], sigma_samples: float) -> NDArray[np.float64]:
    """Apply 1D Gaussian smoothing to suppress sample-level probability jitter."""
    if sigma_samples <= 0.0 or probs.size < 3:
        return probs.copy()
    return np.asarray(
        ndimage.gaussian_filter1d(probs, sigma=float(sigma_samples), mode="nearest"),
        dtype=np.float64,
    )


def _sample_trace_training_points(
    features: NDArray[np.float32],
    true_idx: int,
    sampling_rate_hz: float,
    rng: np.random.Generator,
    ground_roll_idx: int | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Sample balanced onset positives plus hard precursor, coda, and background negatives."""
    n_samples = features.shape[0]
    if true_idx < 4 or true_idx >= n_samples - 4:
        return (
            np.empty((0, N_FEATURES), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )

    indices: list[int] = []
    labels: list[float] = []
    weights: list[float] = []

    # Time-invariant positive onset labels (±0.75 ms) and exclusion band (±1.5 ms)
    pos_radius = max(1, int(round(0.00075 * sampling_rate_hz)))
    excl_radius = max(pos_radius + 1, int(round(0.0015 * sampling_rate_hz)))
    off_weight = 2.0 / float(pos_radius) if pos_radius > 1 else 2.0

    indices.append(true_idx)
    labels.append(1.0)
    weights.append(4.0)
    for delta in range(-pos_radius, pos_radius + 1):
        if delta == 0:
            continue
        idx = true_idx + delta
        if 0 <= idx < n_samples:
            indices.append(idx)
            labels.append(1.0)
            weights.append(off_weight)

    # Hard pre-arrival noise-peak negatives strictly before precursor window [0, pre_far)
    pre_far = max(0, true_idx - int(round(0.012 * sampling_rate_hz)))
    if pre_far > 8:
        pre_score = features[:pre_far, 1] + features[:pre_far, 4]  # c_stalta_med + zp_stalta_med
        n_hard_pre = min(3, pre_far)
        top_pre = np.argsort(pre_score)[-n_hard_pre:]
        for idx in top_pre:
            indices.append(int(idx))
            labels.append(0.0)
            weights.append(1.0)

    # Hard precursor negatives right before onset (-12 ms to -1.5 ms) to reject ringing
    pre_near = max(0, true_idx - max(int(round(0.0015 * sampling_rate_hz)), 3))
    if pre_near > pre_far:
        pre_pool = np.arange(pre_far, pre_near, dtype=np.int64)
        n_pre = min(8, pre_pool.size)
        for idx in rng.choice(pre_pool, size=n_pre, replace=False):
            indices.append(int(idx))
            labels.append(0.0)
            weights.append(1.5)

    # Hard post-arrival negatives (+1.5 ms to +25 ms) so model picks onset rather than peak
    post_near = min(n_samples, true_idx + max(int(round(0.0015 * sampling_rate_hz)), 3))
    post_far = min(n_samples, true_idx + int(round(0.025 * sampling_rate_hz)))
    if post_far > post_near:
        post_pool = np.arange(post_near, post_far, dtype=np.int64)
        n_post = min(10, post_pool.size)
        for idx in rng.choice(post_pool, size=n_post, replace=False):
            indices.append(int(idx))
            labels.append(0.0)
            weights.append(1.5)

    # Hard ground-roll negatives so LightGBM learns to output P ~ 0 on surface waves
    if ground_roll_idx is not None:
        gr_lo = max(true_idx + 4, ground_roll_idx - int(round(0.015 * sampling_rate_hz)))
        gr_hi = min(n_samples, ground_roll_idx + int(round(0.060 * sampling_rate_hz)))
        if gr_hi > gr_lo:
            gr_pool = np.arange(gr_lo, gr_hi, dtype=np.int64)
            n_gr = min(10, gr_pool.size)
            for idx in rng.choice(gr_pool, size=n_gr, replace=False):
                indices.append(int(idx))
                labels.append(0.0)
                weights.append(2.5)

    # Random background negatives across the rest of the trace
    excluded = set(
        range(max(0, true_idx - excl_radius), min(n_samples, true_idx + excl_radius + 1))
    )
    bg_pool = np.array([i for i in range(n_samples) if i not in excluded], dtype=np.int64)
    if bg_pool.size > 0:
        n_bg = min(14, bg_pool.size)
        for idx in rng.choice(bg_pool, size=n_bg, replace=False):
            indices.append(int(idx))
            labels.append(0.0)
            weights.append(1.0)

    idx_arr = np.asarray(indices, dtype=np.int64)
    return (
        features[idx_arr],
        np.asarray(labels, dtype=np.float32),
        np.asarray(weights, dtype=np.float32),
    )


def _generate_split_dataset(
    *,
    split_seed: int,
    n_gathers: int,
    n_traces: int,
    snr_range_db: tuple[float, float],
    prep_base_cfg: PreprocessingConfig,
    wave_type: WaveType = "P",
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    list[tuple[NDArray[np.float32], float, float]],
]:
    """Generate a leakage-free split of training samples and full-trace validation records."""
    rng = np.random.default_rng(split_seed * 1000 + (7 if wave_type == "SH" else 0))
    wavelets: tuple[WaveletType, ...] = ("ricker", "minimum_phase")
    snr_targets = np.linspace(snr_range_db[0], snr_range_db[1], num=n_gathers)

    x_chunks: list[NDArray[np.float32]] = []
    y_chunks: list[NDArray[np.float32]] = []
    w_chunks: list[NDArray[np.float32]] = []
    full_traces: list[tuple[NDArray[np.float32], float, float]] = []

    is_sh = wave_type == "SH"
    for g_idx in range(n_gathers):
        wavelet = wavelets[g_idx % len(wavelets)]
        n_layers = (g_idx % 3) + 1

        if is_sh:
            v1 = float(rng.uniform(75.0, 280.0))
            v2 = float(rng.uniform(max(v1 * 1.35, 180.0), 650.0))
            v3 = float(rng.uniform(max(v2 * 1.35, 450.0), 1600.0))
            h1 = float(rng.uniform(2.5, 8.0))
            h2 = float(rng.uniform(5.0, 14.0))
            dom_freq = float(rng.uniform(15.0, 50.0))
            fs_hz = float((500.0, 1000.0, 2000.0)[g_idx % 3])
            spacing_m = float(rng.uniform(1.0, 2.5))
            near_offset = float(rng.uniform(1.0, 2.5))
            trigger_delay = float(rng.uniform(0.0, 0.025))
            polarity: int = -1 if (g_idx % 2 == 0) else 1
            use_ground_roll = False
            gr_vel = 150.0
            gr_freq = 18.0
            gr_ratio = 0.0
            prep_cfg = PreprocessingConfig(bandpass_low_hz=8.0, bandpass_high_hz=120.0)
        else:
            v1 = float(rng.uniform(250.0, 620.0))
            v2 = float(rng.uniform(max(v1 + 350.0, 900.0), 1700.0))
            v3 = float(rng.uniform(max(v2 + 500.0, 2000.0), 3500.0))
            h1 = float(rng.uniform(2.5, 6.5))
            h2 = float(rng.uniform(6.0, 14.0))
            dom_freq = float(rng.uniform(40.0, 100.0))
            use_ground_roll = bool(g_idx % 2 == 1)
            fs_choices = (500.0, 1000.0, 2000.0, 4000.0)
            fs_hz = float(fs_choices[g_idx % len(fs_choices)])
            spacing_m = (
                float(rng.uniform(2.0, 5.0)) if use_ground_roll else float(rng.uniform(1.5, 2.5))
            )
            near_offset = float(rng.uniform(1.5, 3.0))
            trigger_delay = (
                float(rng.uniform(0.0, 0.018))
                if use_ground_roll
                else float(rng.uniform(0.012, 0.025))
            )
            polarity = -1 if (g_idx % 10 == 0) else 1
            gr_vel = float(rng.uniform(140.0, 260.0))
            gr_freq = float(rng.uniform(14.0, 32.0))
            gr_ratio = float(rng.uniform(4.0, 16.0))
            prep_cfg = prep_base_cfg

        if n_layers == 1:
            layer_model = LayerModel(velocities_m_s=(v1,), thicknesses_m=())
        elif n_layers == 2:
            layer_model = LayerModel(velocities_m_s=(v1, v2), thicknesses_m=(h1,))
        else:
            layer_model = LayerModel(velocities_m_s=(v1, v2, v3), thicknesses_m=(h1, h2))

        offsets_preview = near_offset + np.arange(n_traces, dtype=np.float64) * spacing_m
        fb_preview, _ = compute_refraction_first_breaks(
            offsets_preview, layer_model, trigger_delay_s=trigger_delay
        )
        min_len = 0.50 if (is_sh or use_ground_roll) else 0.25
        rec_len_s = max(min_len, min(1.50, float(np.max(fb_preview)) / 0.78))

        hum_ratio = float(rng.uniform(0.0, 0.25))
        use_attenuation = bool(g_idx % 5 != 0)
        use_coda = bool((g_idx // 2) % 2 == 0)
        coda_ratio = float(rng.uniform(0.10, 0.30)) if use_coda else 0.0

        syn = generate_synthetic_gather(
            SyntheticConfig(
                n_traces=n_traces,
                near_offset_m=near_offset,
                receiver_spacing_m=spacing_m,
                sampling_rate_hz=fs_hz,
                record_length_s=rec_len_s,
                layer_model=layer_model,
                wavelet_type=wavelet,
                dominant_freq_hz=dom_freq,
                polarity=1 if polarity >= 0 else -1,
                snr_db=float(snr_targets[g_idx]),
                add_mains_hum=hum_ratio > 0.02,
                mains_freq_hz=50.0,
                mains_hum_ratio=hum_ratio,
                apply_far_offset_attenuation=use_attenuation,
                dead_trace_probability=0.04,
                corrupted_trace_probability=0.04,
                trigger_delay_s=trigger_delay,
                add_ground_roll=use_ground_roll,
                ground_roll_velocity_m_s=gr_vel,
                ground_roll_freq_hz=gr_freq,
                ground_roll_amp_ratio=gr_ratio,
                add_coda=use_coda,
                coda_amp_ratio=coda_ratio,
                # Strictly disjoint per-gather seed space: split_seed * 1000 + g_idx + 1
                seed=int(split_seed * 1000 + g_idx + 1),
            )
        )
        prep_c, prep_z = preprocess_dual_phase(syn.gather, prep_cfg)
        faulty = set(syn.dead_trace_indices) | set(syn.corrupted_trace_indices)

        for i in range(syn.gather.n_traces):
            if i in faulty or not bool(prep_c.qc.valid_mask[i]):
                continue
            feats = extract_trace_features(
                prep_c.gather.traces[i],
                prep_z.gather.traces[i],
                sampling_rate_hz=syn.gather.sampling_rate_hz,
            )
            true_idx = int(syn.first_break_samples[i])
            gr_idx: int | None = None
            if use_ground_roll:
                t_gr = max(
                    float(syn.first_breaks_s[i]) + 0.018,
                    trigger_delay + float(syn.gather.offsets_m[i]) / gr_vel,
                )
                gr_idx = int(round(t_gr * syn.gather.sampling_rate_hz))
            xs, ys, ws = _sample_trace_training_points(
                feats, true_idx, syn.gather.sampling_rate_hz, rng, ground_roll_idx=gr_idx
            )
            if xs.shape[0] > 0:
                x_chunks.append(xs)
                y_chunks.append(ys)
                w_chunks.append(ws)
                full_traces.append(
                    (feats, float(syn.first_breaks_s[i]), syn.gather.sampling_rate_hz)
                )

    return (
        np.vstack(x_chunks),
        np.concatenate(y_chunks),
        np.concatenate(w_chunks),
        full_traces,
    )


def train_lightgbm_picker(config: TrainingConfig | None = None) -> TrainingSummary:
    """Train a compact LightGBM onset picker on leakage-free synthetic splits and save artifact."""
    lgb = _import_lightgbm()
    cfg = config if config is not None else TrainingConfig()
    prep_base_cfg = PreprocessingConfig.for_wave_type(cfg.wave_type)

    logger.info(
        "training_lgbm_picker_start",
        train_seed=cfg.train_seed,
        val_seed=cfg.val_seed,
        n_train_gathers=cfg.n_train_gathers,
        n_val_gathers=cfg.n_val_gathers,
    )

    x_train, y_train, w_train, _ = _generate_split_dataset(
        split_seed=cfg.train_seed,
        n_gathers=cfg.n_train_gathers,
        n_traces=cfg.n_traces_per_gather,
        snr_range_db=cfg.snr_range_db,
        prep_base_cfg=prep_base_cfg,
        wave_type=cfg.wave_type,
    )
    x_val, y_val, w_val, val_traces = _generate_split_dataset(
        split_seed=cfg.val_seed,
        n_gathers=cfg.n_val_gathers,
        n_traces=cfg.n_traces_per_gather,
        snr_range_db=cfg.snr_range_db,
        prep_base_cfg=prep_base_cfg,
        wave_type=cfg.wave_type,
    )

    dtrain = lgb.Dataset(
        x_train,
        label=y_train,
        weight=w_train,
        feature_name=list(FEATURE_NAMES),
    )
    dval = lgb.Dataset(
        x_val,
        label=y_val,
        weight=w_val,
        reference=dtrain,
        feature_name=list(FEATURE_NAMES),
    )

    params: dict[str, object] = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": cfg.learning_rate,
        "num_leaves": cfg.num_leaves,
        "max_depth": cfg.max_depth,
        "min_data_in_leaf": cfg.min_data_in_leaf,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "seed": cfg.train_seed,
        "verbose": -1,
        "num_threads": 4,
    }

    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=cfg.num_boost_round,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
    )

    # Evaluate validation picking error on full held-out validation traces
    errors_ms: list[float] = []
    eval_cfg = MLPickerConfig()
    for feats, true_s, fs in val_traces:
        probs = np.asarray(
            booster.predict(feats, num_iteration=booster.best_iteration),
            dtype=np.float64,
        )
        probs = _smooth_probabilities(probs, sigma_samples=eval_cfg.sigma_samples_for_fs(fs))
        lo_val = max(int(round(eval_cfg.min_pick_time_s * fs)), 0)
        best_idx = _select_first_onset_idx(probs, lo_val, probs.size, fs, eval_cfg)
        pred_s = best_idx / fs
        errors_ms.append((pred_s - true_s) * 1000.0)

    abs_err = np.abs(np.asarray(errors_ms, dtype=np.float64))
    val_mae_ms = float(np.mean(abs_err))
    val_rmse_ms = float(np.sqrt(np.mean(abs_err * abs_err)))
    val_within_2ms_pct = float(100.0 * np.mean(abs_err <= 2.0))

    model_path = cfg.resolved_output_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_path), num_iteration=booster.best_iteration)

    model_size_bytes = model_path.stat().st_size
    if model_size_bytes >= MAX_MODEL_SIZE_BYTES:
        raise RuntimeError(
            f"Trained LightGBM model ({model_size_bytes} bytes) exceeds 5 MB limit."
        )

    meta_path = model_path.with_suffix(".meta.json")
    summary = TrainingSummary(
        model_path=model_path.name,
        meta_path=meta_path.name,
        model_size_bytes=model_size_bytes,
        train_seed=cfg.train_seed,
        val_seed=cfg.val_seed,
        n_train_samples=int(x_train.shape[0]),
        n_val_samples=int(x_val.shape[0]),
        best_iteration=int(booster.best_iteration),
        val_mae_ms=val_mae_ms,
        val_rmse_ms=val_rmse_ms,
        val_within_2ms_pct=val_within_2ms_pct,
        feature_names=FEATURE_NAMES,
    )
    meta_path.write_text(json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8")

    logger.info(
        "training_lgbm_picker_complete",
        wave_type=cfg.wave_type,
        model_size_kb=round(model_size_bytes / 1024.0, 1),
        best_iteration=summary.best_iteration,
        val_mae_ms=round(val_mae_ms, 2),
        val_within_2ms_pct=round(val_within_2ms_pct, 1),
    )
    return summary


def train_all_lightgbm_pickers() -> tuple[TrainingSummary, TrainingSummary]:
    """Train both dedicated compact LightGBM pickers (`wave_type='P'` and `'SH'`)."""
    return (
        train_lightgbm_picker(TrainingConfig(wave_type="P")),
        train_lightgbm_picker(TrainingConfig(wave_type="SH")),
    )


class LightGBMFirstBreakPicker:
    """Loaded LightGBM first-break picker supporting dual-phase gather inference."""

    def __init__(self, config: MLPickerConfig | None = None) -> None:
        lgb_mod = _import_lightgbm()
        self.config = config if config is not None else MLPickerConfig()
        model_path = resolve_model_path(
            explicit_path=self.config.model_path,
            wave_type=self.config.wave_type,
        )
        self.model_path = model_path
        if not model_path.exists():
            raise FileNotFoundError(
                f"LightGBM model artifact not found at '{model_path}'. "
                "Run `train_lightgbm_picker()` first."
            )
        self._booster: lgb.Booster = lgb_mod.Booster(model_file=str(model_path))
        self._predict_lock = threading.Lock()
        model_features = tuple(self._booster.feature_name())
        if model_features != FEATURE_NAMES:
            raise ValueError(
                "Model feature names/order do not match code FEATURE_NAMES: "
                f"expected {FEATURE_NAMES}, got {model_features}."
            )

    def predict_trace_probabilities(
        self,
        trace_causal: NDArray[np.float64],
        trace_zero_phase: NDArray[np.float64],
        sampling_rate_hz: float,
    ) -> NDArray[np.float64]:
        """Compute smoothed per-sample first-break probability curve in `[0, 1]`."""
        n = trace_causal.size
        if n == 0 or (
            float(np.ptp(trace_causal)) == 0.0 and float(np.ptp(trace_zero_phase)) == 0.0
        ):
            return np.zeros(n, dtype=np.float64)

        feats = extract_trace_features(trace_causal, trace_zero_phase, sampling_rate_hz)
        with self._predict_lock:
            raw_probs = np.asarray(self._booster.predict(feats, num_threads=1), dtype=np.float64)
        smoothed = _smooth_probabilities(
            raw_probs, sigma_samples=self.config.sigma_samples_for_fs(sampling_rate_hz)
        )
        return np.clip(smoothed, 0.0, 1.0)

    def pick_gather(
        self,
        gather: SeismicGather,
        *,
        prep_causal: PreprocessedGather | None = None,
        prep_zero_phase: PreprocessedGather | None = None,
        prep_config: PreprocessingConfig | None = None,
        valid_mask: NDArray[np.bool_] | None = None,
    ) -> MLPickResult:
        """Pick first breaks across a gather using dual-phase features and LightGBM."""
        if prep_causal is None or prep_zero_phase is None:
            prep_causal, prep_zero_phase = preprocess_dual_phase(gather, prep_config)

        n_traces = gather.n_traces
        n_samples = gather.n_samples
        fs = gather.sampling_rate_hz

        probs_matrix = np.zeros((n_traces, n_samples), dtype=np.float64)
        pick_times = np.full(n_traces, np.nan, dtype=np.float64)
        pick_samples = np.full(n_traces, -1, dtype=np.int64)
        scores = np.zeros(n_traces, dtype=np.float64)
        picked_mask = np.zeros(n_traces, dtype=np.bool_)

        effective_valid = (
            valid_mask if valid_mask is not None else prep_causal.qc.valid_mask
        )
        dead_set = set(gather.dead_trace_indices) | set(prep_causal.qc.dead_indices)

        min_idx = max(int(round(self.config.min_pick_time_s * fs)), 0)
        lo_global = min_idx
        hi_global = n_samples
        if self.config.search_window_s is not None:
            lo_global = max(lo_global, int(np.floor(self.config.search_window_s[0] * fs)))
            hi_global = min(hi_global, int(np.ceil(self.config.search_window_s[1] * fs)))

        # Batch feature extraction across valid traces for fast vectorized LightGBM inference
        active_indices: list[int] = []
        feature_blocks: list[NDArray[np.float32]] = []
        for i in range(n_traces):
            if i in dead_set or not bool(effective_valid[i]):
                continue
            active_indices.append(i)
            feature_blocks.append(
                extract_trace_features(
                    prep_causal.gather.traces[i],
                    prep_zero_phase.gather.traces[i],
                    sampling_rate_hz=fs,
                )
            )

        if active_indices and hi_global > lo_global:
            stacked = np.vstack(feature_blocks)
            with self._predict_lock:
                all_preds = np.asarray(
                    self._booster.predict(stacked, num_threads=1), dtype=np.float64
                )
            sigma_samples = self.config.sigma_samples_for_fs(fs)
            for block_pos, tr_idx in enumerate(active_indices):
                start = block_pos * n_samples
                trace_probs = _smooth_probabilities(
                    all_preds[start : start + n_samples],
                    sigma_samples=sigma_samples,
                )
                trace_probs = np.clip(trace_probs, 0.0, 1.0)
                probs_matrix[tr_idx] = trace_probs

                best_idx = _select_first_onset_idx(
                    trace_probs, lo_global, hi_global, fs, self.config
                )
                pick_samples[tr_idx] = best_idx
                pick_times[tr_idx] = gather.start_time_s + (best_idx / fs)
                scores[tr_idx] = float(trace_probs[best_idx])
                picked_mask[tr_idx] = True

        return MLPickResult(
            picks=PickResult(
                method="lightgbm",
                pick_times_s=pick_times,
                pick_samples=pick_samples,
                scores=scores,
                valid_mask=picked_mask,
            ),
            probabilities=probs_matrix,
        )
