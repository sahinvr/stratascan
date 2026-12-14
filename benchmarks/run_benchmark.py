"""Reproducible SNR benchmark evaluating classic STA/LTA and AIC first-break pickers.

Evaluates MAE (ms), RMSE (ms), and within-2 ms accuracy across three realistic SNR buckets:
- 2-5 dB (low SNR)
- 5-10 dB (medium SNR)
- 10-20 dB (high SNR)

Usage:
    python benchmarks/run_benchmark.py
    python benchmarks/run_benchmark.py --gathers-per-bucket 20 --seed 42
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from stratascan.io.synthetic import (
    LayerModel,
    SyntheticConfig,
    WaveletType,
    generate_synthetic_gather,
)
from stratascan.logging import configure_logging
from stratascan.picking.aic import AICConfig, pick_gather_aic
from stratascan.picking.sta_lta import STALTAConfig, pick_gather_sta_lta
from stratascan.preprocessing.filters import PreprocessingConfig, preprocess_gather

SNR_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("2-5 dB", 2.0, 5.0),
    ("5-10 dB", 5.0, 10.0),
    ("10-20 dB", 10.0, 20.0),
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
    mae_ms = float(np.mean(abs_err))
    rmse_ms = float(np.sqrt(np.mean(abs_err * abs_err)))
    within_2ms_pct = float(100.0 * np.mean(abs_err <= 2.0))

    return BenchmarkRow(
        snr_bucket=snr_bucket,
        method=method,
        n_traces=n_picked,
        mae_ms=mae_ms,
        rmse_ms=rmse_ms,
        within_2ms_pct=within_2ms_pct,
        pick_rate_pct=pick_rate_pct,
    )


def run_benchmark(
    *,
    gathers_per_bucket: int = 12,
    n_traces: int = 24,
    seed: int = 42,
) -> list[BenchmarkRow]:
    """Run reproducible synthetic benchmark for STA/LTA and AIC across all SNR buckets."""
    rng = np.random.default_rng(seed)
    wavelets: tuple[WaveletType, ...] = ("ricker", "minimum_phase")

    prep_cfg = PreprocessingConfig(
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
    sta_lta_cfg = STALTAConfig()
    aic_cfg = AICConfig()

    rows: list[BenchmarkRow] = []
    all_errors: dict[str, list[float]] = {"STA/LTA": [], "AIC": []}
    total_healthy_overall = 0

    for bucket_idx, (bucket_label, snr_low, snr_high) in enumerate(SNR_BUCKETS):
        snr_targets = np.linspace(snr_low, snr_high, num=gathers_per_bucket)
        bucket_errors: dict[str, list[float]] = {"STA/LTA": [], "AIC": []}
        bucket_healthy = 0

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
            syn = generate_synthetic_gather(syn_cfg)
            prep = preprocess_gather(syn.gather, config=prep_cfg)

            sta_res = pick_gather_sta_lta(
                prep.gather, config=sta_lta_cfg, valid_mask=prep.qc.valid_mask
            )
            aic_res = pick_gather_aic(prep.gather, config=aic_cfg, valid_mask=prep.qc.valid_mask)

            faulty_gt = set(syn.dead_trace_indices) | set(syn.corrupted_trace_indices)
            for tr_idx in range(syn.gather.n_traces):
                if tr_idx in faulty_gt:
                    continue
                bucket_healthy += 1
                total_healthy_overall += 1
                truth_s = float(syn.first_breaks_s[tr_idx])

                if sta_res.valid_mask[tr_idx] and np.isfinite(sta_res.pick_times_s[tr_idx]):
                    err_ms = (float(sta_res.pick_times_s[tr_idx]) - truth_s) * 1000.0
                    bucket_errors["STA/LTA"].append(err_ms)
                    all_errors["STA/LTA"].append(err_ms)

                if aic_res.valid_mask[tr_idx] and np.isfinite(aic_res.pick_times_s[tr_idx]):
                    err_ms = (float(aic_res.pick_times_s[tr_idx]) - truth_s) * 1000.0
                    bucket_errors["AIC"].append(err_ms)
                    all_errors["AIC"].append(err_ms)

        for method in ("STA/LTA", "AIC"):
            rows.append(
                _evaluate_errors(
                    snr_bucket=bucket_label,
                    method=method,
                    errors_ms=bucket_errors[method],
                    total_healthy=bucket_healthy,
                )
            )

    for method in ("STA/LTA", "AIC"):
        rows.append(
            _evaluate_errors(
                snr_bucket="Overall",
                method=method,
                errors_ms=all_errors[method],
                total_healthy=total_healthy_overall,
            )
        )

    return rows


def format_markdown_table(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a clean GitHub-flavored Markdown table."""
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


def main() -> None:
    """CLI entrypoint for reproducible Phase 2 baseline benchmarking."""
    parser = argparse.ArgumentParser(
        description="Benchmark classic STA/LTA and AIC first-break pickers across SNR buckets."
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
        help="Master random seed for deterministic reproduction (default: 42).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write JSON benchmark metrics.",
    )
    args = parser.parse_args()

    configure_logging(level="WARNING", log_format="console")
    rows = run_benchmark(gathers_per_bucket=args.gathers_per_bucket, seed=args.seed)

    print(
        f"\nStrataScan Phase 2 Baseline Benchmark "
        f"(gathers/bucket={args.gathers_per_bucket}, seed={args.seed})\n"
    )
    print(format_markdown_table(rows))
    print()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps([asdict(r) for r in rows], indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
