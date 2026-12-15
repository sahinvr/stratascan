"""Hybrid consensus first-break picker combining STA/LTA, AIC, LightGBM, and physics filtering.

Produces final picks with calibrated `[0, 1]` confidence scores (`high` / `medium` / `low`)
and explicit human-in-the-loop `flagged_reason` diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stratascan.io.reader import SeismicGather
from stratascan.modeling.refraction import WaveType
from stratascan.picking.aic import AICConfig, pick_gather_aic, pick_trace_aic
from stratascan.picking.base import PickResult
from stratascan.picking.features import preprocess_dual_phase
from stratascan.picking.ml_picker import (
    LightGBMFirstBreakPicker,
    MLPickerConfig,
    MLPickResult,
)
from stratascan.picking.physics_filter import (
    PhysicsFilterConfig,
    PhysicsFilterResult,
    filter_picks_physics,
)
from stratascan.picking.sta_lta import STALTAConfig, pick_gather_sta_lta
from stratascan.preprocessing.filters import (
    ChannelQCReport,
    PreprocessingConfig,
    preprocess_gather,
)

ConfidenceLevel = Literal["high", "medium", "low"]
PickerMode = Literal["hybrid", "aic_physics", "sta_lta_physics"]


@dataclass(frozen=True)
class EnsembleConfig:
    """Configuration for the hybrid STA/LTA + AIC + LightGBM + physics ensemble picker."""

    prep_config: PreprocessingConfig | None = None
    sta_lta_config: STALTAConfig | None = None
    aic_config: AICConfig | None = None
    ml_config: MLPickerConfig = field(default_factory=MLPickerConfig)
    wave_type: WaveType = "P"
    picker_mode: PickerMode = "hybrid"
    physics_config: PhysicsFilterConfig | None = None

    agreement_tolerance_s: float = 0.0025
    guided_search_radius_s: float = 0.0060
    guided_min_ml_prob: float = 0.20

    high_confidence_threshold: float = 0.72
    medium_confidence_threshold: float = 0.45

    def __post_init__(self) -> None:
        if self.agreement_tolerance_s <= 0.0 or self.guided_search_radius_s <= 0.0:
            raise ValueError("agreement_tolerance_s and guided_search_radius_s must be positive.")
        if not (0.0 < self.medium_confidence_threshold < self.high_confidence_threshold <= 1.0):
            raise ValueError("Confidence thresholds must satisfy 0 < medium < high <= 1.")


@dataclass(frozen=True)
class EnsemblePickResult:
    """Final hybrid first-break picks paired with calibrated confidence and diagnostics."""

    pick_times_s: NDArray[np.float64]
    pick_samples: NDArray[np.int64]
    confidence_scores: NDArray[np.float64]
    confidence_levels: tuple[ConfidenceLevel, ...]
    flagged_reasons: tuple[str | None, ...]
    local_snr_db: NDArray[np.float64]
    physics_residuals_ms: NDArray[np.float64]
    valid_mask: NDArray[np.bool_]
    qc: ChannelQCReport
    sta_lta_result: PickResult
    aic_result: PickResult
    ml_result: MLPickResult
    physics_result: PhysicsFilterResult
    processed_traces: NDArray[np.float64] | None = None
    muted_indices: tuple[int, ...] = ()
    manual_override_indices: tuple[int, ...] = ()

    @property
    def n_traces(self) -> int:
        """Total number of traces in the gather."""
        return int(self.pick_times_s.size)

    @property
    def n_picked(self) -> int:
        """Number of traces with finite valid picks."""
        return int(np.sum(self.valid_mask & np.isfinite(self.pick_times_s)))

    def as_pick_result(self) -> PickResult:
        """Convert to a standard `PickResult` view."""
        return PickResult(
            method="hybrid_ensemble",
            pick_times_s=self.pick_times_s,
            pick_samples=self.pick_samples,
            scores=self.confidence_scores,
            valid_mask=self.valid_mask,
        )


def estimate_local_snr_db(
    trace: NDArray[np.float64],
    pick_time_s: float,
    sampling_rate_hz: float,
    *,
    pre_window_s: float = 0.025,
    guard_s: float = 0.002,
    post_window_s: float = 0.020,
) -> float:
    """Estimate local post-pick to pre-pick SNR (dB) around a first-break time."""
    if not np.isfinite(pick_time_s) or float(np.ptp(trace)) == 0.0:
        return float("nan")

    n = trace.size
    pick_idx = int(round(pick_time_s * sampling_rate_hz))
    if pick_idx <= 2 or pick_idx >= n - 2:
        return float("nan")

    guard = max(int(round(guard_s * sampling_rate_hz)), 1)
    pre_end = max(pick_idx - guard, 2)
    pre_start = max(0, pre_end - max(int(round(pre_window_s * sampling_rate_hz)), 4))

    post_start = pick_idx
    post_end = min(n, pick_idx + max(int(round(post_window_s * sampling_rate_hz)), 4))

    pre_seg = trace[pre_start:pre_end]
    post_seg = trace[post_start:post_end]
    if pre_seg.size == 0 or post_seg.size == 0:
        return float("nan")

    pre_rms = float(np.sqrt(np.mean(pre_seg * pre_seg)))
    post_rms = float(np.sqrt(np.mean(post_seg * post_seg)))
    snr_db = 20.0 * float(np.log10((post_rms + 1e-12) / (pre_rms + 1e-12)))
    return float(np.clip(snr_db, -10.0, 35.0))


def _fuse_single_trace_candidates(
    t_ml: float,
    s_ml: float,
    t_aic: float,
    s_aic: float,
    t_sta: float,
    s_sta: float,
    tol_s: float,
) -> tuple[float, float, float, bool]:
    """Fuse ML, AIC, and STA/LTA candidates into `(pick_s, weight, spread_ms, disagreed)`."""
    has_ml = np.isfinite(t_ml)
    has_aic = np.isfinite(t_aic)
    has_sta = np.isfinite(t_sta)

    if not (has_ml or has_aic or has_sta):
        return float("nan"), 0.0, float("inf"), True

    if has_ml and has_aic and has_sta:
        d_ma = abs(t_ml - t_aic)
        d_ms = abs(t_ml - t_sta)
        d_as = abs(t_aic - t_sta)

        if d_ma <= tol_s and d_ms <= tol_s:
            # All 3 pickers agree tightly
            w_ml = 0.55 * max(s_ml, 0.25)
            w_aic = 0.30 * max(s_aic, 0.25)
            w_sta = 0.15 * max(s_sta, 0.25)
            t_fused = (w_ml * t_ml + w_aic * t_aic + w_sta * t_sta) / (w_ml + w_aic + w_sta)
            spread_ms = max(d_ma, d_ms, d_as) * 1000.0
            return t_fused, min(1.0, 0.7 * s_ml + 0.3), spread_ms, False

        if d_ma <= tol_s:
            # ML and AIC agree
            w_ml = 0.65 * max(s_ml, 0.25)
            w_aic = 0.35 * max(s_aic, 0.25)
            t_fused = (w_ml * t_ml + w_aic * t_aic) / (w_ml + w_aic)
            return t_fused, min(1.0, 0.75 * s_ml + 0.20), d_ma * 1000.0, False

        if d_ms <= tol_s:
            # ML and STA/LTA agree
            w_ml = 0.70 * max(s_ml, 0.25)
            w_sta = 0.30 * max(s_sta, 0.25)
            t_fused = (w_ml * t_ml + w_sta * t_sta) / (w_ml + w_sta)
            return t_fused, min(1.0, 0.70 * s_ml + 0.15), d_ms * 1000.0, False

        if d_as <= tol_s and s_ml < 0.65:
            # Classic pickers agree while ML has low confidence
            w_aic = 0.65 * max(s_aic, 0.25)
            w_sta = 0.35 * max(s_sta, 0.25)
            t_fused = (w_aic * t_aic + w_sta * t_sta) / (w_aic + w_sta)
            return t_fused, min(0.85, 0.5 * s_aic + 0.3 * s_sta), d_as * 1000.0, False

        # Disagreement across pickers: trust ML if confident, else best weighted candidate
        min_pair_ms = min(d_ma, d_ms, d_as) * 1000.0
        if s_ml >= 0.35:
            return t_ml, max(0.25, s_ml * 0.8), min_pair_ms, True
        best_t, best_s = max(
            ((t_ml, s_ml), (t_aic, s_aic), (t_sta, s_sta)),
            key=lambda pair: pair[1],
        )
        return best_t, min(0.22, max(0.15, best_s * 0.35)), min_pair_ms, True

    # Fallback when fewer than 3 methods returned finite picks
    candidates = [
        (t, s)
        for t, s, ok in ((t_ml, s_ml, has_ml), (t_aic, s_aic, has_aic), (t_sta, s_sta, has_sta))
        if ok
    ]
    best_t, best_s = max(candidates, key=lambda pair: pair[1])
    return best_t, max(0.25, best_s), 5.0, True


def pick_gather_ensemble(
    gather: SeismicGather,
    config: EnsembleConfig | None = None,
    *,
    ml_picker: LightGBMFirstBreakPicker | None = None,
    muted_indices: set[int] | tuple[int, ...] | None = None,
    manual_overrides_s: dict[int, float] | None = None,
) -> EnsemblePickResult:
    """Run hybrid STA/LTA + AIC + LightGBM picking with real pre-filter HIL & physics filtering."""
    if gather.start_time_s != 0.0:
        t0 = float(gather.start_time_s)
        rel_overrides = (
            {int(idx): float(t_val) - t0 for idx, t_val in manual_overrides_s.items()}
            if manual_overrides_s is not None
            else None
        )
        rel_res = pick_gather_ensemble(
            replace(gather, start_time_s=0.0),
            config=config,
            ml_picker=ml_picker,
            muted_indices=muted_indices,
            manual_overrides_s=rel_overrides,
        )
        return replace(
            rel_res,
            pick_times_s=rel_res.pick_times_s + t0,
            sta_lta_result=replace(
                rel_res.sta_lta_result, pick_times_s=rel_res.sta_lta_result.pick_times_s + t0
            ),
            aic_result=replace(
                rel_res.aic_result, pick_times_s=rel_res.aic_result.pick_times_s + t0
            ),
            ml_result=replace(
                rel_res.ml_result,
                picks=replace(
                    rel_res.ml_result.picks,
                    pick_times_s=rel_res.ml_result.picks.pick_times_s + t0,
                ),
            ),
            physics_result=replace(
                rel_res.physics_result,
                filtered_times_s=rel_res.physics_result.filtered_times_s + t0,
                reference_curve_s=rel_res.physics_result.reference_curve_s + t0,
            ),
        )

    cfg = config if config is not None else EnsembleConfig()
    prep_cfg = (
        cfg.prep_config
        if cfg.prep_config is not None
        else PreprocessingConfig.for_wave_type(cfg.wave_type)
    )
    sta_cfg = (
        cfg.sta_lta_config
        if cfg.sta_lta_config is not None
        else STALTAConfig.for_wave_type(cfg.wave_type)
    )
    aic_cfg = (
        cfg.aic_config
        if cfg.aic_config is not None
        else AICConfig.for_wave_type(cfg.wave_type)
    )
    phys_cfg = (
        cfg.physics_config
        if cfg.physics_config is not None
        else PhysicsFilterConfig.for_wave_type(cfg.wave_type)
    )
    use_ml = cfg.picker_mode == "hybrid"
    picker: LightGBMFirstBreakPicker | None = None
    if use_ml:
        if ml_picker is not None:
            picker = ml_picker
        else:
            ml_cfg = (
                replace(cfg.ml_config, wave_type=cfg.wave_type)
                if cfg.ml_config.model_path is None and cfg.ml_config.wave_type != cfg.wave_type
                else cfg.ml_config
            )
            picker = LightGBMFirstBreakPicker(ml_cfg)
        prep_causal, prep_zp = preprocess_dual_phase(gather, prep_cfg)
        prep_active = prep_zp if prep_cfg.zero_phase else prep_causal
    else:
        prep_active = preprocess_gather(gather, prep_cfg)
        prep_causal = (
            prep_active
            if not prep_cfg.zero_phase
            else preprocess_gather(gather, replace(prep_cfg, zero_phase=False))
        )
        prep_zp = prep_active

    qc = prep_active.qc
    fs = gather.sampling_rate_hz
    n_traces = gather.n_traces
    n_samples = gather.n_samples

    muted_set: set[int] = (
        {int(i) for i in muted_indices if 0 <= int(i) < n_traces}
        if muted_indices is not None
        else set()
    )
    active_overrides: dict[int, float] = {}
    if manual_overrides_s is not None:
        for raw_idx, raw_t in manual_overrides_s.items():
            idx = int(raw_idx)
            if 0 <= idx < n_traces and idx not in muted_set and np.isfinite(raw_t):
                active_overrides[idx] = float(raw_t)

    effective_valid = qc.valid_mask.copy()
    for m_idx in muted_set:
        effective_valid[m_idx] = False

    sta_res = pick_gather_sta_lta(
        prep_active.gather, config=sta_cfg, valid_mask=effective_valid
    )
    aic_res = pick_gather_aic(
        prep_active.gather, config=aic_cfg, valid_mask=effective_valid
    )
    if use_ml and picker is not None:
        ml_res = picker.pick_gather(
            gather,
            prep_causal=prep_causal,
            prep_zero_phase=prep_zp,
            valid_mask=effective_valid,
        )
    else:
        ml_res = MLPickResult(
            picks=PickResult(
                method="lightgbm",
                pick_samples=np.full(n_traces, -1, dtype=np.int64),
                pick_times_s=np.full(n_traces, np.nan, dtype=np.float64),
                scores=np.zeros(n_traces, dtype=np.float64),
                valid_mask=np.zeros(n_traces, dtype=np.bool_),
            ),
            probabilities=np.zeros((n_traces, n_samples), dtype=np.float64),
        )

    # 1. Per-trace consensus fusion + pre-filter HIL anchoring
    consensus_times = np.full(n_traces, np.nan, dtype=np.float64)
    consensus_weights = np.zeros(n_traces, dtype=np.float64)
    initial_spread_ms = np.full(n_traces, np.nan, dtype=np.float64)
    disagreed_mask = np.zeros(n_traces, dtype=np.bool_)
    pinned_mask = np.zeros(n_traces, dtype=np.bool_)

    for i in range(n_traces):
        if i in active_overrides:
            consensus_times[i] = active_overrides[i]
            consensus_weights[i] = 2.5
            pinned_mask[i] = True
            effective_valid[i] = True
            continue
        if not bool(effective_valid[i]):
            continue
        if cfg.picker_mode == "aic_physics":
            consensus_times[i] = float(aic_res.pick_times_s[i])
            consensus_weights[i] = max(0.25, float(aic_res.scores[i]))
            continue
        if cfg.picker_mode == "sta_lta_physics":
            consensus_times[i] = float(sta_res.pick_times_s[i])
            consensus_weights[i] = max(0.25, float(sta_res.scores[i]))
            continue
        t_c, w_c, sp_ms, disagreed = _fuse_single_trace_candidates(
            t_ml=float(ml_res.picks.pick_times_s[i]),
            s_ml=float(ml_res.picks.scores[i]),
            t_aic=float(aic_res.pick_times_s[i]),
            s_aic=float(aic_res.scores[i]),
            t_sta=float(sta_res.pick_times_s[i]),
            s_sta=float(sta_res.scores[i]),
            tol_s=cfg.agreement_tolerance_s,
        )
        consensus_times[i] = t_c
        consensus_weights[i] = w_c
        initial_spread_ms[i] = sp_ms
        disagreed_mask[i] = disagreed

    # 2. First-pass physics spatial filter to build coherent reference traveltime curve
    has_offsets = gather.has_valid_offsets
    if has_offsets:
        phys_pass1 = filter_picks_physics(
            offsets_m=gather.offsets_m,
            pick_times_s=consensus_times,
            scores=consensus_weights,
            valid_mask=effective_valid,
            pinned_mask=pinned_mask,
            config=phys_cfg,
        )
    else:
        phys_pass1 = PhysicsFilterResult(
            filtered_times_s=consensus_times.copy(),
            reference_curve_s=consensus_times.copy(),
            residuals_s=np.where(effective_valid, 0.0, np.nan),
            outlier_mask=np.zeros(n_traces, dtype=np.bool_),
            monotonicity_violated_mask=np.zeros(n_traces, dtype=np.bool_),
            repaired_mask=np.zeros(n_traces, dtype=np.bool_),
        )

    # 3. Physics-guided local re-picking for outliers or disagreed traces far from reference curve
    t0_offset = gather.start_time_s
    refined_times = consensus_times.copy()
    refined_weights = consensus_weights.copy()
    guided_corrected = np.zeros(n_traces, dtype=np.bool_)

    if has_offsets:
        for i in range(n_traces):
            if not bool(effective_valid[i]) or bool(pinned_mask[i]):
                continue
            t_ref = float(phys_pass1.reference_curve_s[i])
            if not np.isfinite(t_ref):
                continue

            needs_refinement = bool(phys_pass1.outlier_mask[i]) or (
                bool(disagreed_mask[i])
                and np.isfinite(phys_pass1.residuals_s[i])
                and abs(float(phys_pass1.residuals_s[i])) > 0.0030
            )
            if not needs_refinement:
                continue

            t_ref_rel = t_ref - t0_offset
            if cfg.picker_mode == "aic_physics":
                aic_lo = max(0.0, t_ref_rel - 0.025)
                aic_hi = min((n_samples - 1) / fs, t_ref_rel + 0.020)
                _, t_local_aic_rel, _ = pick_trace_aic(
                    prep_active.gather.traces[i],
                    sampling_rate_hz=fs,
                    config=AICConfig(
                        use_auto_window=False,
                        min_margin_s=aic_cfg.min_margin_s,
                        search_window_s=(aic_lo, aic_hi),
                    ),
                )
                if np.isfinite(t_local_aic_rel) and abs(t_local_aic_rel - t_ref_rel) <= 0.0040:
                    refined_times[i] = t0_offset + t_local_aic_rel
                    refined_weights[i] = 0.65
                else:
                    refined_times[i] = t_ref
                    refined_weights[i] = 0.25
                guided_corrected[i] = True
                continue
            if cfg.picker_mode == "sta_lta_physics":
                refined_times[i] = t_ref
                refined_weights[i] = 0.25
                guided_corrected[i] = True
                continue

            lo_s = max(0.0, t_ref_rel - cfg.guided_search_radius_s)
            hi_s = min((n_samples - 1) / fs, t_ref_rel + cfg.guided_search_radius_s)
            lo_idx = int(np.floor(lo_s * fs))
            hi_idx = min(n_samples, int(np.ceil(hi_s * fs)) + 1)

            if hi_idx > lo_idx + 2:
                prob_slice = ml_res.probabilities[i, lo_idx:hi_idx]
                best_local = int(np.argmax(prob_slice))
                best_prob = float(prob_slice[best_local])
                t_local_ml = t0_offset + (lo_idx + best_local) / fs

                if best_prob >= cfg.guided_min_ml_prob:
                    # Cross-check with local windowed AIC inside the guided window
                    aic_lo = max(0.0, t_ref_rel - 0.025)
                    aic_hi = min((n_samples - 1) / fs, t_ref_rel + 0.020)
                    _, t_local_aic_rel, _ = pick_trace_aic(
                        prep_active.gather.traces[i],
                        sampling_rate_hz=fs,
                        config=AICConfig(
                            use_auto_window=False,
                            min_margin_s=aic_cfg.min_margin_s,
                            search_window_s=(aic_lo, aic_hi),
                        ),
                    )
                    t_local_aic = (
                        t0_offset + t_local_aic_rel
                        if np.isfinite(t_local_aic_rel)
                        else float("nan")
                    )
                    if np.isfinite(t_local_aic) and abs(t_local_aic - t_local_ml) <= 0.0020:
                        refined_times[i] = 0.65 * t_local_ml + 0.35 * t_local_aic
                    else:
                        refined_times[i] = t_local_ml
                    refined_weights[i] = max(0.35, best_prob)
                else:
                    refined_times[i] = t_ref
                    refined_weights[i] = 0.25
                guided_corrected[i] = True

        phys_final = filter_picks_physics(
            offsets_m=gather.offsets_m,
            pick_times_s=refined_times,
            scores=refined_weights,
            valid_mask=effective_valid,
            pinned_mask=pinned_mask,
            config=phys_cfg,
        )
        final_times = phys_final.filtered_times_s.copy()
    else:
        phys_final = phys_pass1
        final_times = refined_times.copy()

    # 4. Calibrated [0, 1] confidence scoring & Human-in-the-Loop flagging
    final_samples = np.full(n_traces, -1, dtype=np.int64)
    confidence_scores = np.zeros(n_traces, dtype=np.float64)
    confidence_levels: list[ConfidenceLevel] = []
    flagged_reasons: list[str | None] = []
    local_snr_db = np.full(n_traces, np.nan, dtype=np.float64)
    physics_residuals_ms = np.full(n_traces, np.nan, dtype=np.float64)
    final_valid = np.zeros(n_traces, dtype=np.bool_)

    dead_set = set(qc.dead_indices)
    corrupted_set = set(qc.corrupted_indices)

    for i in range(n_traces):
        if i in muted_set:
            final_times[i] = float("nan")
            confidence_levels.append("low")
            flagged_reasons.append("manual_muted")
            continue
        if i in active_overrides:
            t_ov = active_overrides[i]
            final_times[i] = t_ov
            sample_idx = int(np.clip(round((t_ov - t0_offset) * fs), 0, n_samples - 1))
            final_samples[i] = sample_idx
            final_valid[i] = True
            local_snr_db[i] = estimate_local_snr_db(
                prep_causal.gather.traces[i], t_ov - t0_offset, sampling_rate_hz=fs
            )
            res_s = (
                float(phys_final.residuals_s[i])
                if np.isfinite(phys_final.residuals_s[i])
                else 0.0
            )
            physics_residuals_ms[i] = res_s * 1000.0
            confidence_scores[i] = 1.0
            confidence_levels.append("high")
            flagged_reasons.append("manual_hil_override")
            continue
        if i in dead_set:
            confidence_levels.append("low")
            flagged_reasons.append("dead_channel")
            continue
        if i in corrupted_set:
            confidence_levels.append("low")
            flagged_reasons.append("corrupted_channel")
            continue

        t_pick = float(final_times[i])
        if not np.isfinite(t_pick):
            confidence_levels.append("low")
            flagged_reasons.append("unpicked_trace")
            continue

        sample_idx = int(np.clip(round((t_pick - t0_offset) * fs), 0, n_samples - 1))
        final_samples[i] = sample_idx
        final_valid[i] = True

        # Local ML probability at the final pick (±1 sample tolerance) when ML ran
        ml_local_prob = 0.0
        if use_ml:
            p_lo = max(0, sample_idx - 1)
            p_hi = min(n_samples, sample_idx + 2)
            ml_local_prob = float(np.max(ml_res.probabilities[i, p_lo:p_hi]))

        # Local SNR around final pick (computed on causal filtered trace to avoid precursor bias)
        snr_i = estimate_local_snr_db(
            prep_causal.gather.traces[i], t_pick - t0_offset, sampling_rate_hz=fs
        )
        local_snr_db[i] = snr_i
        snr_score = float(np.clip((snr_i - 0.0) / 14.0, 0.05, 1.0)) if np.isfinite(snr_i) else 0.3

        # Agreement relative to final pick
        dists_ms = [
            abs(t_cand - t_pick) * 1000.0
            for t_cand in (
                float(ml_res.picks.pick_times_s[i]),
                float(aic_res.pick_times_s[i]),
                float(sta_res.pick_times_s[i]),
            )
            if np.isfinite(t_cand)
        ]
        # Median distance of component pickers to final pick (robust to 1 outlier picker)
        agree_err_ms = float(np.median(dists_ms)) if dists_ms else 10.0
        agree_score = float(np.exp(-agree_err_ms / 4.0))

        # Physics residual score
        res_s = float(phys_final.residuals_s[i]) if np.isfinite(phys_final.residuals_s[i]) else 0.0
        res_ms = res_s * 1000.0
        physics_residuals_ms[i] = res_ms
        was_corrected = bool(guided_corrected[i] or phys_final.repaired_mask[i])
        phys_score = float(np.exp(-abs(res_ms) / 3.0)) * (0.65 if was_corrected else 1.0)

        if use_ml:
            conf = float(
                np.clip(
                    0.35 * ml_local_prob
                    + 0.25 * agree_score
                    + 0.20 * snr_score
                    + 0.20 * phys_score,
                    0.0,
                    1.0,
                )
            )
        else:
            conf = float(
                np.clip(
                    0.40 * agree_score + 0.30 * snr_score + 0.30 * phys_score,
                    0.0,
                    1.0,
                )
            )
        confidence_scores[i] = conf

        if conf >= cfg.high_confidence_threshold and not was_corrected:
            level: ConfidenceLevel = "high"
            reason: str | None = None
        elif conf >= cfg.medium_confidence_threshold:
            level = "medium"
            if was_corrected:
                reason = "physics_outlier_corrected"
            elif np.isfinite(snr_i) and snr_i < 6.0:
                reason = "low_local_snr"
            elif disagreed_mask[i]:
                reason = "picker_disagreement"
            else:
                reason = "moderate_confidence"
        else:
            level = "low"
            if was_corrected:
                reason = "physics_outlier_corrected"
            elif np.isfinite(snr_i) and snr_i < 4.0:
                reason = "low_local_snr"
            elif use_ml and ml_local_prob < 0.30:
                reason = "low_ml_confidence"
            else:
                reason = "picker_disagreement"

        confidence_levels.append(level)
        flagged_reasons.append(reason)

    return EnsemblePickResult(
        pick_times_s=final_times,
        pick_samples=final_samples,
        confidence_scores=confidence_scores,
        confidence_levels=tuple(confidence_levels),
        flagged_reasons=tuple(flagged_reasons),
        local_snr_db=local_snr_db,
        physics_residuals_ms=physics_residuals_ms,
        valid_mask=final_valid,
        qc=qc,
        sta_lta_result=sta_res,
        aic_result=aic_res,
        ml_result=ml_res,
        physics_result=phys_final,
        processed_traces=prep_active.gather.traces,
        muted_indices=tuple(sorted(muted_set)),
        manual_override_indices=tuple(sorted(active_overrides)),
    )
