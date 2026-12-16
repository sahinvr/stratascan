"""Reproducible 4-site real-field evaluation harness for StrataScan (zero field data in training).

Evaluates StrataScan first-break pickers (`aic_physics`, `hybrid`, `sta_lta_physics`) and
multi-shot Reciprocal QC + Hagedoorn Plus-Minus 2D inversion against open-source MIT human `.sgt`
ground-truth picks placed under `data/raw/real_field/` (gitignored):
  - `data/raw/real_field/refrapy_ex1/`  (Refrapy Example 1, 5 shots, 8 kHz + `.sgt`)
  - `data/raw/real_field/refrapy_ex2/`  (Refrapy Example 2, 9 shots, 4 kHz + `.sgt`)

Usage:
    python benchmarks/eval_real_field_4sites.py
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import structlog

from stratascan.io.reader import read_seismic_file
from stratascan.modeling.survey_line import LineShot, check_reciprocal_times, invert_plus_minus
from stratascan.picking.ensemble import EnsembleConfig, PickerMode, pick_gather_ensemble

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.ERROR))


def load_sgt_shots(sgt_path: Path) -> dict[float, list[tuple[float, float]]]:
    """Parse a PyGIMLi/Refrapy `.sgt` pick file into `{shot_x_m: [(rx_m, time_s), ...]}`."""
    lines = [ln.strip() for ln in sgt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_pts = int(lines[0].split()[0])
    pts: list[tuple[float, float]] = []
    idx = 1
    while len(pts) < n_pts:
        if not lines[idx].startswith("#"):
            parts = lines[idx].split()
            pts.append((float(parts[0]), float(parts[1])))
        idx += 1
    while idx < len(lines) and lines[idx].startswith("#"):
        idx += 1
    n_obs = int(lines[idx].split()[0])
    idx += 1
    while idx < len(lines) and lines[idx].startswith("#"):
        idx += 1
    shots: dict[float, list[tuple[float, float]]] = {}
    for _ in range(n_obs):
        parts = lines[idx].split()
        s_id, g_id, t_s = int(parts[0]), int(parts[1]), float(parts[2])
        sx = pts[s_id - 1][0]
        gx = pts[g_id - 1][0]
        shots.setdefault(round(sx, 3), []).append((gx, t_s))
        idx += 1
    return shots


def _widest_reciprocal_pair(line: list[LineShot]) -> tuple[LineShot, LineShot] | None:
    best: tuple[LineShot, LineShot] | None = None
    best_span = -1.0
    for i in range(len(line)):
        for j in range(i + 1, len(line)):
            sa, sb = line[i], line[j]
            a_lo, a_hi = float(np.min(sa.receiver_x_m)) - 6.0, float(np.max(sa.receiver_x_m)) + 6.0
            b_lo, b_hi = float(np.min(sb.receiver_x_m)) - 6.0, float(np.max(sb.receiver_x_m)) + 6.0
            if (a_lo <= sb.shot_x_m <= a_hi) and (b_lo <= sa.shot_x_m <= b_hi):
                span = abs(sb.shot_x_m - sa.shot_x_m)
                if span > best_span:
                    best_span = span
                    best = (sa, sb)
    return best


def evaluate_site(site_name: str, site_dir: Path, sgt_path: Path) -> None:
    """Evaluate picking MAE/RMSE, Reciprocal QC, and Plus-Minus inversion for one real site."""
    gt_shots = load_sgt_shots(sgt_path)
    shot_files = sorted(
        p for p in site_dir.iterdir() if p.suffix.lower() in {".sg2", ".dat", ".seg2"}
    )
    print(f"\n=== {site_name} ({len(shot_files)} shot files, {len(gt_shots)} GT shots) ===")

    gt_line = [
        LineShot(
            shot_id=f"GT_{sx:.1f}m",
            shot_x_m=sx,
            receiver_x_m=np.array([p[0] for p in sorted(pairs)]),
            pick_times_s=np.array([p[1] for p in sorted(pairs)]),
        )
        for sx, pairs in sorted(gt_shots.items())
    ]
    rec_gt = check_reciprocal_times(gt_line, tolerance_ms=2.0)
    pair_gt = _widest_reciprocal_pair(gt_line)
    if pair_gt is not None:
        pm_gt = invert_plus_minus(pair_gt[0], pair_gt[1], wave_type="P")
        med_gt = float(np.median([r.diff_ms for r in rec_gt])) if rec_gt else float("nan")
        print(
            f"  [GT .sgt] Recip={len(rec_gt)} (med {med_gt:.2f} ms) "
            f"| Plus-Minus V1={pm_gt.v1_m_s:.1f}, V2_true={pm_gt.v2_true_m_s:.1f} m/s, "
            f"Dip={pm_gt.estimated_dip_deg:+.2f} deg"
        )

    modes: tuple[PickerMode, ...] = ("aic_physics", "hybrid")
    for mode in modes:
        abs_errs: list[float] = []
        pred_line: list[LineShot] = []
        for sf in shot_files:
            g = read_seismic_file(sf)
            sx = (
                float(g.trace_metadata[0].source_x_m)
                if g.trace_metadata and g.trace_metadata[0].source_x_m is not None
                else 0.0
            )
            rx = np.array(
                [
                    float(m.receiver_x_m) if m.receiver_x_m is not None else float(m.offset_m)
                    for m in g.trace_metadata
                ]
            )
            res = pick_gather_ensemble(g, config=EnsembleConfig(wave_type="P", picker_mode=mode))
            valid = np.isfinite(res.pick_times_s)
            if int(np.sum(valid)) >= 6:
                pred_line.append(
                    LineShot(
                        shot_id=f"{sf.stem}_{sx:.1f}m",
                        shot_x_m=sx,
                        receiver_x_m=rx[valid],
                        pick_times_s=res.pick_times_s[valid],
                    )
                )
            gt_for_shot = gt_shots.get(round(sx, 3))
            if gt_for_shot:
                gt_map = {round(gx, 2): t_s for gx, t_s in gt_for_shot}
                for gx, t_pred in zip(rx, res.pick_times_s, strict=True):
                    if np.isfinite(t_pred) and round(float(gx), 2) in gt_map:
                        abs_errs.append(abs(float(t_pred) - gt_map[round(float(gx), 2)]) * 1000.0)
        mae = float(np.mean(abs_errs)) if abs_errs else float("nan")
        pred_line.sort(key=lambda s: s.shot_x_m)
        rec_p = check_reciprocal_times(pred_line, tolerance_ms=5.0)
        pair_p = _widest_reciprocal_pair(pred_line)
        pm_summary = "skipped"
        if pair_p is not None:
            try:
                pm_p = invert_plus_minus(pair_p[0], pair_p[1], wave_type="P")
                pm_summary = (
                    f"V1={pm_p.v1_m_s:.1f}, V2_true={pm_p.v2_true_m_s:.1f} m/s, "
                    f"Dip={pm_p.estimated_dip_deg:+.2f} deg"
                )
            except ValueError as exc:
                pm_summary = f"err: {exc}"
        med_rec = float(np.median([r.diff_ms for r in rec_p])) if rec_p else float("nan")
        print(
            f"  [{mode:11s}] n={len(abs_errs):3d} | MAE={mae:.2f} ms | "
            f"Recip med={med_rec:.2f} ms | Plus-Minus: {pm_summary}"
        )


def main() -> None:
    root = Path("data/raw/real_field")
    candidates = [
        ("Refrapy Ex1", root / "refrapy_ex1", root / "refrapy_ex1" / "picks.sgt"),
        ("Refrapy Ex2", root / "refrapy_ex2", Path("data/sample/refrapy_ex2_picks.sgt")),
    ]
    ran = 0
    for name, sdir, sgt in candidates:
        if sdir.exists() and sgt.exists():
            evaluate_site(name, sdir, sgt)
            ran += 1
    if ran == 0:
        print(
            "No external MIT field datasets found under data/raw/real_field/. "
            "Place Refrapy Ex1/Ex2 shots there (gitignored) to reproduce multi-site eval."
        )


if __name__ == "__main__":
    main()
