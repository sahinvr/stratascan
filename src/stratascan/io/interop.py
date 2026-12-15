"""Ecosystem interoperability bridges: PyGIMLi/Refrapy .sgt, SeisImager, and Geopsy Vs(z)."""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from stratascan.modeling.vs30 import VsLayer

VsProfileFormat = Literal["geopsy_4col", "thickness_vs", "depth_range_vs"]


@dataclass(frozen=True)
class ShotPickRecord:
    """Single shot's geophone positions and first-break arrival times for `.sgt` export."""

    shot_x_m: float
    receiver_x_m: tuple[float, ...]
    pick_times_s: tuple[float | None, ...]
    shot_y_m: float = 0.0
    receiver_y_m: tuple[float, ...] | None = None


@dataclass(frozen=True)
class ExternalVsProfile:
    """Validated external `Vs(z)` layered profile parsed from Geopsy, MASW, or borehole text."""

    layers: tuple[VsLayer, ...]
    detected_format: VsProfileFormat
    source_label: str = "external_vs_profile"
    warnings: tuple[str, ...] = ()


def export_sgt_picks(
    shots: Sequence[ShotPickRecord],
    *,
    coord_tol_m: float = 1e-3,
) -> str:
    """Export one or more shots' picks to PyGIMLi / Refrapy unified `.sgt` format.

    Deduplicates sensor `(x, y)` coordinates within `coord_tol_m`, assigns 1-based sensor IDs
    sorted by `(x, y)`, and emits `#s g t` traveltime rows in seconds.
    """
    if not shots:
        raise ValueError("At least one shot is required to export `.sgt` picks.")

    sensors: list[tuple[float, float]] = []

    def _register_sensor(x: float, y: float) -> int:
        for idx, (sx, sy) in enumerate(sensors):
            if abs(sx - x) <= coord_tol_m and abs(sy - y) <= coord_tol_m:
                return idx
        sensors.append((float(x), float(y)))
        return len(sensors) - 1

    raw_measurements: list[tuple[float, float, float, float, float]] = []
    for shot in shots:
        if len(shot.receiver_x_m) != len(shot.pick_times_s):
            raise ValueError("receiver_x_m and pick_times_s must have matching lengths.")
        ry_seq = (
            shot.receiver_y_m
            if shot.receiver_y_m is not None
            else tuple(0.0 for _ in shot.receiver_x_m)
        )
        if len(ry_seq) != len(shot.receiver_x_m):
            raise ValueError("receiver_y_m length must match receiver_x_m.")

        _register_sensor(shot.shot_x_m, shot.shot_y_m)
        for rx, ry, t_s in zip(shot.receiver_x_m, ry_seq, shot.pick_times_s, strict=True):
            _register_sensor(rx, ry)
            if t_s is not None and math.isfinite(t_s) and t_s >= 0.0:
                raw_measurements.append((shot.shot_x_m, shot.shot_y_m, rx, ry, float(t_s)))

    if not raw_measurements:
        raise ValueError("No finite non-negative first-break picks available for `.sgt` export.")

    # Sort unique sensors by (x, y) for clean Refrapy / PyGIMLi compatibility
    sensors.sort(key=lambda pt: (pt[0], pt[1]))

    def _find_id(x: float, y: float) -> int:
        for idx, (sx, sy) in enumerate(sensors):
            if abs(sx - x) <= coord_tol_m and abs(sy - y) <= coord_tol_m:
                return idx + 1  # 1-based SGT sensor index
        raise ValueError(f"Unregistered sensor coordinate ({x}, {y}).")

    lines: list[str] = [f"{len(sensors)} # shot/geophone points", "#x y"]
    for sx, sy in sensors:
        lines.append(f"{sx:.3f} {sy:.3f}")

    meas_rows: list[str] = []
    for sx, sy, rx, ry, t_s in raw_measurements:
        s_id = _find_id(sx, sy)
        g_id = _find_id(rx, ry)
        if s_id == g_id:
            continue
        meas_rows.append(f"{s_id} {g_id} {t_s:.6f}")

    if not meas_rows:
        raise ValueError("All picks had zero shot-receiver separation; cannot export `.sgt`.")

    lines.append(f"{len(meas_rows)} # measurements")
    lines.append("#s g t")
    lines.extend(meas_rows)
    return "\n".join(lines) + "\n"


def export_seisimager_picks(
    shot_x_m: float,
    receiver_x_m: Sequence[float],
    pick_times_s: Sequence[float | None],
) -> str:
    """Export single-shot first-break picks to SeisImager/Pickwin tabular text (ms)."""
    if len(receiver_x_m) != len(pick_times_s):
        raise ValueError("receiver_x_m and pick_times_s must have matching lengths.")
    rows: list[tuple[float, float]] = []
    for rx, t_s in zip(receiver_x_m, pick_times_s, strict=True):
        if t_s is not None and math.isfinite(t_s) and t_s >= 0.0:
            rows.append((float(rx), float(t_s) * 1000.0))
    if not rows:
        raise ValueError("No valid picks available for SeisImager export.")
    lines = [
        f"# StrataScan SeisImager/Pickwin First-Break Export | Shot_X_m={shot_x_m:.3f}",
        "Receiver_X_m\tOffset_m\tPick_Time_ms",
    ]
    for rx, t_ms in rows:
        lines.append(f"{rx:.3f}\t{abs(rx - shot_x_m):.3f}\t{t_ms:.4f}")
    return "\n".join(lines) + "\n"


def _parse_optional_positive(token: str) -> float | None:
    cleaned = token.strip().lower()
    if cleaned in ("", "-", "none", "null", "inf", "infinity", "halfspace", "half-space"):
        return None
    val = float(cleaned)
    if not math.isfinite(val):
        return None
    if val == 0.0:
        return None
    if val < 0.0:
        raise ValueError(f"Negative depth/thickness value '{token}' is physically invalid.")
    return val


def parse_external_vs_profile(
    raw_text: str,
    *,
    source_label: str = "external_vs_profile",
) -> ExternalVsProfile:
    """Parse external Geopsy / MASW / borehole `Vs(z)` layered profile text into `VsLayer`s.

    Supported formats (whitespace-, tab-, or comma-separated; `#` comment lines ignored):
    1. **Geopsy 4-column** (`thickness_m  vp_m_s  vs_m_s  density`, where `thickness=0` is
       half-space).
    2. **2-column** (`thickness_m, vs_m_s`, where `0`/`-`/`inf`/`none` on final row is half-space).
    3. **3-column depth range** (`top_depth_m, bottom_depth_m, vs_m_s`).
    """
    if not raw_text or not raw_text.strip():
        raise ValueError("External Vs(z) profile text is empty.")

    header_tokens: list[str] = []
    data_rows: list[list[str]] = []

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            # Capture potential column header hint inside comment
            hint = line.lstrip("#").strip().lower()
            if any(k in hint for k in ("vs", "thick", "depth", "top", "vp")):
                header_tokens = [tok.strip() for tok in hint.replace(",", " ").split() if tok]
            continue

        # Detect comma vs whitespace delimiter per line
        if "," in line:
            parts = [cell.strip() for cell in next(csv.reader(io.StringIO(line)))]
        else:
            parts = line.split()

        if not parts:
            continue

        # Skip plain-text header row (non-numeric first column)
        try:
            float(parts[0])
        except ValueError:
            if not data_rows:
                header_tokens = [p.strip().lower() for p in parts]
                continue
            # Allow final half-space row starting with "-", "inf", or "none"
            if parts[0].strip().lower() not in ("-", "inf", "infinity", "none", "halfspace"):
                raise ValueError(f"Unparseable numeric row in Vs profile: '{raw_line}'") from None

        data_rows.append(parts)

    if not data_rows:
        raise ValueError("No numeric layer rows found in external Vs(z) profile.")

    # Geopsy gpdc outputs sometimes start with a single-integer layer count line
    if len(data_rows[0]) == 1 and len(data_rows) > 1:
        try:
            declared = int(float(data_rows[0][0]))
            if declared == len(data_rows) - 1:
                data_rows = data_rows[1:]
        except ValueError:
            pass

    col_counts = {len(r) for r in data_rows}
    if len(col_counts) > 1:
        raise ValueError(f"Inconsistent column counts across Vs profile rows: {sorted(col_counts)}")
    ncols = next(iter(col_counts))

    warnings: list[str] = []
    layers: list[VsLayer] = []
    detected: VsProfileFormat

    if ncols >= 4:
        detected = "geopsy_4col"
        for idx, row in enumerate(data_rows):
            thick = _parse_optional_positive(row[0])
            vs_val = float(row[2])
            if not math.isfinite(vs_val) or vs_val <= 0.0:
                raise ValueError(f"Row {idx + 1}: Vs must be finite and > 0, got {row[2]!r}.")
            if thick is None and idx < len(data_rows) - 1:
                raise ValueError(
                    f"Row {idx + 1}: zero/infinite half-space thickness is only valid on last row."
                )
            layers.append(VsLayer(thickness_m=thick, vs_m_s=vs_val))
    elif ncols == 3:
        detected = "depth_range_vs"
        prev_bot = 0.0
        for idx, row in enumerate(data_rows):
            top = float(row[0])
            bot = _parse_optional_positive(row[1])
            vs_val = float(row[2])
            if not math.isfinite(top) or top < 0.0:
                raise ValueError(f"Row {idx + 1}: invalid top depth {row[0]!r}.")
            if not math.isfinite(vs_val) or vs_val <= 0.0:
                raise ValueError(f"Row {idx + 1}: Vs must be finite and > 0, got {row[2]!r}.")
            if idx == 0 and top > 1e-3:
                warnings.append(
                    f"First layer starts at {top:.2f} m rather than 0.0 m; "
                    "top thickness was computed from (bottom - top)."
                )
            elif idx > 0 and abs(top - prev_bot) > 0.05:
                warnings.append(
                    f"Depth discontinuity between layer {idx} ({prev_bot:.2f} m) "
                    f"and layer {idx + 1} ({top:.2f} m)."
                )
            if bot is None:
                if idx < len(data_rows) - 1:
                    raise ValueError(
                        f"Row {idx + 1}: open bottom depth is only valid on the deepest layer."
                    )
                thick = None
            else:
                if bot <= top:
                    raise ValueError(
                        f"Row {idx + 1}: bottom depth ({bot}) must exceed top depth ({top})."
                    )
                thick = bot - top
                prev_bot = bot
            layers.append(VsLayer(thickness_m=thick, vs_m_s=vs_val))
    elif ncols == 2:
        detected = "thickness_vs"
        if any("depth" in tok for tok in header_tokens) and not any(
            "thick" in tok for tok in header_tokens
        ):
            warnings.append(
                "2-column input interpreted as (thickness_m, vs_m_s); "
                "use 3 columns (top_m, bottom_m, vs_m_s) for explicit depth intervals."
            )
        for idx, row in enumerate(data_rows):
            thick = _parse_optional_positive(row[0])
            vs_val = float(row[1])
            if not math.isfinite(vs_val) or vs_val <= 0.0:
                raise ValueError(f"Row {idx + 1}: Vs must be finite and > 0, got {row[1]!r}.")
            if thick is None and idx < len(data_rows) - 1:
                raise ValueError(
                    f"Row {idx + 1}: zero/infinite thickness is only valid on the deepest layer."
                )
            layers.append(VsLayer(thickness_m=thick, vs_m_s=vs_val))
    else:
        raise ValueError(
            f"Unsupported column count ({ncols}) in Vs(z) profile. "
            "Expected 2 (thickness, Vs), 3 (top, bottom, Vs), or 4 (Geopsy: h, Vp, Vs, rho)."
        )

    return ExternalVsProfile(
        layers=tuple(layers),
        detected_format=detected,
        source_label=source_label,
        warnings=tuple(warnings),
    )


__all__ = [
    "ExternalVsProfile",
    "ShotPickRecord",
    "VsProfileFormat",
    "export_seisimager_picks",
    "export_sgt_picks",
    "parse_external_vs_profile",
]
