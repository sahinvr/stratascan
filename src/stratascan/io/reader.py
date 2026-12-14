"""ObsPy-based SEG-2 and SEG-Y seismic gather reader, validator, and SEG-Y writer."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from obspy import Stream, Trace, UTCDateTime
from obspy import read as obspy_read
from obspy.core.trace import Stats
from obspy.io.segy.segy import SEGYBinaryFileHeader, SEGYTraceHeader

from stratascan.logging import get_logger

logger = get_logger(__name__)

SeismicFileFormat = Literal["SEGY", "SEG2"]
GatherFormat = Literal["SEGY", "SEG2", "SYNTHETIC"]

SEGY_EXTENSIONS: frozenset[str] = frozenset({".sgy", ".segy"})
SEG2_EXTENSIONS: frozenset[str] = frozenset({".sg2", ".seg2", ".dat"})

_FLOAT_TOKEN_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


class SeismicIOError(Exception):
    """Base exception for seismic file I/O failures."""


class UnsupportedFormatError(SeismicIOError):
    """Raised when an input file does not match supported SEG-Y or SEG-2 formats."""


class SeismicValidationError(SeismicIOError):
    """Raised when a seismic file or gather fails structural or numerical validation."""


@dataclass(frozen=True)
class TraceMetadata:
    """Header metadata extracted for a single seismic trace."""

    channel_index: int
    channel_number: int
    offset_m: float | None = None
    receiver_x_m: float | None = None
    source_x_m: float | None = None
    receiver_y_m: float | None = None
    source_y_m: float | None = None
    delay_s: float = 0.0
    is_dead: bool = False


@dataclass(frozen=True)
class SeismicGather:
    """Validated 2D shot gather with uniform sampling rate and trace length."""

    traces: NDArray[np.float64]
    sampling_rate_hz: float
    offsets_m: NDArray[np.float64]
    file_format: GatherFormat
    source_path: Path | None = None
    start_time_s: float = 0.0
    trace_metadata: tuple[TraceMetadata, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.traces.ndim != 2:
            raise SeismicValidationError(
                f"Expected 2D traces array (n_traces, n_samples), got shape {self.traces.shape}."
            )
        n_traces, n_samples = self.traces.shape
        if n_traces == 0 or n_samples == 0:
            raise SeismicValidationError(
                "Seismic gather must contain at least 1 trace and 1 sample."
            )
        if not np.isfinite(self.sampling_rate_hz) or self.sampling_rate_hz <= 0.0:
            raise SeismicValidationError(
                f"Sampling rate must be positive and finite, got {self.sampling_rate_hz}."
            )
        if not np.isfinite(self.start_time_s):
            raise SeismicValidationError(
                f"start_time_s must be finite, got {self.start_time_s}."
            )
        if self.offsets_m.shape != (n_traces,):
            raise SeismicValidationError(
                f"Offsets shape {self.offsets_m.shape} does not match n_traces={n_traces}."
            )
        if not np.all(np.isfinite(self.traces)):
            raise SeismicValidationError("Seismic trace data contains NaN or infinite values.")

    @property
    def n_traces(self) -> int:
        """Number of channels/traces in the gather."""
        return int(self.traces.shape[0])

    @property
    def n_samples(self) -> int:
        """Number of time samples per trace."""
        return int(self.traces.shape[1])

    @property
    def dt_s(self) -> float:
        """Sample interval in seconds."""
        return 1.0 / self.sampling_rate_hz

    @property
    def duration_s(self) -> float:
        """Total record duration in seconds."""
        return (self.n_samples - 1) * self.dt_s

    @property
    def time_axis_s(self) -> NDArray[np.float64]:
        """Time axis in seconds corresponding to each sample."""
        return self.start_time_s + np.arange(self.n_samples, dtype=np.float64) * self.dt_s

    @property
    def dead_trace_indices(self) -> tuple[int, ...]:
        """Indices of traces flagged as dead (zero variance / flat line)."""
        return tuple(meta.channel_index for meta in self.trace_metadata if meta.is_dead)

    @property
    def has_valid_offsets(self) -> bool:
        """Return True if all offsets are finite (and non-degenerate for multi-trace gathers)."""
        if not bool(np.all(np.isfinite(self.offsets_m))):
            return False
        return not (self.n_traces > 1 and bool(np.allclose(self.offsets_m, self.offsets_m[0])))


def detect_seismic_format(path: Path) -> SeismicFileFormat:
    """Infer seismic file format (`SEGY` or `SEG2`) from file extension."""
    suffix = path.suffix.lower()
    if suffix in SEGY_EXTENSIONS:
        return "SEGY"
    if suffix in SEG2_EXTENSIONS:
        return "SEG2"
    supported = sorted(SEGY_EXTENSIONS | SEG2_EXTENSIONS)
    raise UnsupportedFormatError(
        f"Unsupported seismic file extension '{suffix or '<none>'}'. "
        f"Supported extensions: {', '.join(supported)}."
    )


def _parse_float(value: Any) -> float | None:
    """Safely parse a numeric value or string containing a float (e.g., '12.5 m')."""
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        parsed = float(value)
        return parsed if np.isfinite(parsed) else None
    if isinstance(value, str):
        match = _FLOAT_TOKEN_RE.search(value.strip())
        if match:
            parsed = float(match.group(0))
            return parsed if np.isfinite(parsed) else None
    return None


def _parse_int(value: Any, default: int) -> int:
    """Safely parse an integer header field."""
    parsed = _parse_float(value)
    if parsed is None:
        return default
    return int(round(parsed))


def _segy_coordinate_multiplier(scalar: int) -> float:
    """Convert SEG-Y rev1 coordinate scalar to a multiplicative factor."""
    if scalar > 0:
        return float(scalar)
    if scalar < 0:
        return 1.0 / float(abs(scalar))
    return 1.0


def _is_trace_dead(samples: NDArray[np.float64]) -> bool:
    """Detect completely flat or zero-amplitude traces."""
    return bool(np.ptp(samples) == 0.0)


def _extract_segy_metadata(trace: Trace, idx: int, is_dead: bool) -> TraceMetadata:
    """Extract channel geometry and timing headers from a SEG-Y ObsPy Trace."""
    segy_stats = getattr(trace.stats, "segy", None)
    header = getattr(segy_stats, "trace_header", None) if segy_stats is not None else None

    if header is None:
        return TraceMetadata(
            channel_index=idx,
            channel_number=idx + 1,
            is_dead=is_dead,
        )

    channel_number = _parse_int(
        getattr(header, "trace_number_within_the_original_field_record", None)
        or getattr(header, "trace_sequence_number_within_line", None),
        default=idx + 1,
    )

    coord_scalar = _parse_int(
        getattr(header, "scalar_to_be_applied_to_all_coordinates", 0),
        default=0,
    )
    multiplier = _segy_coordinate_multiplier(coord_scalar)

    raw_src_x = _parse_float(getattr(header, "source_coordinate_x", None))
    raw_src_y = _parse_float(getattr(header, "source_coordinate_y", None))
    raw_grp_x = _parse_float(getattr(header, "group_coordinate_x", None))
    raw_grp_y = _parse_float(getattr(header, "group_coordinate_y", None))
    raw_dist = _parse_float(
        getattr(
            header,
            "distance_from_center_of_the_source_point_to_the_center_of_the_receiver_group",
            None,
        )
    )

    source_x_m: float | None = None
    receiver_x_m: float | None = None
    source_y_m: float | None = None
    receiver_y_m: float | None = None
    offset_m: float | None = None

    coord_units = _parse_int(getattr(header, "coordinate_units", None), default=0)
    has_coords = any(
        val is not None and val != 0.0 for val in (raw_src_x, raw_src_y, raw_grp_x, raw_grp_y)
    )
    has_declared_origin_coords = (
        (coord_scalar != 0 or coord_units != 0)
        and raw_src_x is not None
        and raw_grp_x is not None
    )
    if has_coords or has_declared_origin_coords:
        source_x_m = (raw_src_x or 0.0) * multiplier
        receiver_x_m = (raw_grp_x or 0.0) * multiplier
        source_y_m = (raw_src_y or 0.0) * multiplier
        receiver_y_m = (raw_grp_y or 0.0) * multiplier
        offset_m = math.hypot(receiver_x_m - source_x_m, receiver_y_m - source_y_m)
    elif raw_dist is not None and raw_dist != 0.0:
        offset_m = abs(raw_dist)

    delay_ms = _parse_float(getattr(header, "delay_recording_time", None)) or 0.0

    return TraceMetadata(
        channel_index=idx,
        channel_number=channel_number,
        offset_m=offset_m,
        receiver_x_m=receiver_x_m,
        source_x_m=source_x_m,
        receiver_y_m=receiver_y_m,
        source_y_m=source_y_m,
        delay_s=delay_ms / 1000.0,
        is_dead=is_dead,
    )


def _extract_seg2_metadata(trace: Trace, idx: int, is_dead: bool) -> TraceMetadata:
    """Extract channel geometry and timing headers from a SEG-2 ObsPy Trace."""
    seg2_hdr = getattr(trace.stats, "seg2", None)
    if seg2_hdr is None:
        return TraceMetadata(
            channel_index=idx,
            channel_number=idx + 1,
            is_dead=is_dead,
        )

    channel_number = _parse_int(seg2_hdr.get("CHANNEL_NUMBER"), default=idx + 1)
    receiver_x_m = _parse_float(seg2_hdr.get("RECEIVER_LOCATION"))
    source_x_m = _parse_float(seg2_hdr.get("SOURCE_LOCATION"))
    distance = _parse_float(seg2_hdr.get("DISTANCE"))

    offset_m: float | None = None
    if receiver_x_m is not None and source_x_m is not None:
        offset_m = abs(receiver_x_m - source_x_m)
    elif distance is not None:
        offset_m = abs(distance)
    elif receiver_x_m is not None:
        offset_m = abs(receiver_x_m)

    delay_s = _parse_float(seg2_hdr.get("DELAY")) or 0.0

    return TraceMetadata(
        channel_index=idx,
        channel_number=channel_number,
        offset_m=offset_m,
        receiver_x_m=receiver_x_m,
        source_x_m=source_x_m,
        delay_s=delay_s,
        is_dead=is_dead,
    )


def read_seismic_file(
    path: str | Path,
    *,
    file_format: SeismicFileFormat | None = None,
    max_file_size_mb: float = 100.0,
    allow_all_dead: bool = False,
    trim_pretrigger: bool = True,
) -> SeismicGather:
    """Read and validate a SEG-Y or SEG-2 file into a `SeismicGather`.

    Args:
        path: Path to the SEG-Y (`.sgy`, `.segy`) or SEG-2 (`.sg2`, `.seg2`, `.dat`) file.
        file_format: Optional explicit format override (`"SEGY"` or `"SEG2"`).
        max_file_size_mb: Upper bound on file size in megabytes as a safety guard.
        allow_all_dead: If False, raises `SeismicValidationError` when every trace is flat/dead.

    Returns:
        Validated `SeismicGather` containing float64 traces and extracted metadata.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Seismic file not found: {file_path}")
    if not file_path.is_file():
        raise SeismicIOError(f"Expected a file path, got directory or special path: {file_path}")

    file_size = file_path.stat().st_size
    if file_size == 0:
        raise SeismicValidationError(f"Seismic file is empty: {file_path}")
    max_bytes = int(max_file_size_mb * 1024 * 1024)
    if file_size > max_bytes:
        raise SeismicValidationError(
            f"Seismic file size ({file_size / (1024 * 1024):.2f} MB) exceeds "
            f"limit ({max_file_size_mb:.2f} MB)."
        )

    fmt: SeismicFileFormat = (
        file_format if file_format is not None else detect_seismic_format(file_path)
    )

    try:
        if fmt == "SEGY":
            stream: Stream = obspy_read(str(file_path), format="SEGY", unpack_trace_headers=True)
        else:
            stream = obspy_read(str(file_path), format="SEG2")
    except Exception as exc:
        raise SeismicIOError(f"Failed to read {fmt} file '{file_path.name}': {exc}") from exc

    return stream_to_gather(
        stream=stream,
        file_format=fmt,
        source_path=file_path,
        allow_all_dead=allow_all_dead,
        trim_pretrigger=trim_pretrigger,
    )


def stream_to_gather(
    stream: Stream,
    *,
    file_format: GatherFormat,
    source_path: Path | None = None,
    allow_all_dead: bool = False,
    trim_pretrigger: bool = True,
) -> SeismicGather:
    """Validate an ObsPy `Stream` and convert it to a `SeismicGather`."""
    if len(stream) == 0:
        raise SeismicValidationError("Seismic stream contains zero traces.")

    ref_sr = float(stream[0].stats.sampling_rate)
    if not np.isfinite(ref_sr) or ref_sr <= 0.0:
        raise SeismicValidationError(f"Invalid sampling rate in trace 0: {ref_sr}.")

    ref_npts = int(stream[0].stats.npts)
    if ref_npts <= 0:
        raise SeismicValidationError(f"Trace 0 has invalid sample count: {ref_npts}.")

    warnings_list: list[str] = []
    trace_rows: list[NDArray[np.float64]] = []
    metadata_list: list[TraceMetadata] = []
    offsets_list: list[float] = []

    for idx, tr in enumerate(stream):
        sr = float(tr.stats.sampling_rate)
        if not np.isfinite(sr) or sr <= 0.0:
            raise SeismicValidationError(f"Trace {idx} has invalid sampling rate: {sr}.")
        if not np.isclose(sr, ref_sr, rtol=1e-6, atol=0.0):
            raise SeismicValidationError(
                f"Inconsistent sampling rate at trace {idx}: {sr} Hz vs trace 0 ({ref_sr} Hz)."
            )

        data = np.asarray(tr.data, dtype=np.float64)
        if data.ndim != 1 or data.size != ref_npts:
            raise SeismicValidationError(
                f"Inconsistent sample count at trace {idx}: {data.size} vs trace 0 ({ref_npts})."
            )
        if not np.all(np.isfinite(data)):
            raise SeismicValidationError(f"Trace {idx} contains NaN or infinite sample values.")

        dead = _is_trace_dead(data)
        if file_format == "SEGY":
            meta = _extract_segy_metadata(tr, idx, is_dead=dead)
        elif file_format == "SEG2":
            meta = _extract_seg2_metadata(tr, idx, is_dead=dead)
        else:
            meta = TraceMetadata(channel_index=idx, channel_number=idx + 1, is_dead=dead)

        trace_rows.append(data)
        metadata_list.append(meta)
        offsets_list.append(meta.offset_m if meta.offset_m is not None else float("nan"))

    traces_matrix = np.vstack(trace_rows)

    # Handle uniform negative pre-trigger DELAY (trim) and uniform positive DELAY (start_time_s)
    start_time_s = 0.0
    if metadata_list:
        delays = [m.delay_s for m in metadata_list]
        first_delay = delays[0]
        delay_span = max(delays) - min(delays)
        if trim_pretrigger and first_delay < -1e-6 and delay_span <= 1e-4:
            pre_samples = int(round(-first_delay * ref_sr))
            if 0 < pre_samples < traces_matrix.shape[1] - 16:
                traces_matrix = np.ascontiguousarray(traces_matrix[:, pre_samples:])
                updated_meta: list[TraceMetadata] = []
                for idx, m in enumerate(metadata_list):
                    updated_meta.append(
                        TraceMetadata(
                            channel_index=m.channel_index,
                            channel_number=m.channel_number,
                            offset_m=m.offset_m,
                            receiver_x_m=m.receiver_x_m,
                            source_x_m=m.source_x_m,
                            receiver_y_m=m.receiver_y_m,
                            source_y_m=m.source_y_m,
                            delay_s=0.0,
                            is_dead=_is_trace_dead(traces_matrix[idx]),
                        )
                    )
                metadata_list = updated_meta
                warnings_list.append(
                    f"Trimmed {pre_samples} pre-trigger sample(s) ({-first_delay:.3f} s) from "
                    f"uniform negative DELAY header so t=0 aligns with shot trigger."
                )
            else:
                warnings_list.append(
                    f"Negative DELAY ({first_delay:.4f} s, {pre_samples} samples) could not be "
                    "trimmed without leaving <16 trace samples; timing referenced to 0.0 s."
                )
        elif first_delay < -1e-6:
            warnings_list.append(
                f"Negative DELAY ({first_delay:.4f} s) was not trimmed; "
                "timing remains referenced to file start (0.0 s)."
            )
        elif first_delay > 1e-6 and delay_span <= 1e-4:
            start_time_s = float(first_delay)
            warnings_list.append(
                f"Positive uniform DELAY header ({start_time_s:.4f} s) preserved in "
                "start_time_s / time_axis_s."
            )
        elif delay_span > 1e-4:
            warnings_list.append(
                f"Non-uniform trace DELAY headers detected "
                f"(range {min(delays):.4f}..{max(delays):.4f} s); timing referenced to 0.0 s."
            )

    # Warn on split-spread geometry along whichever survey axis (X or Y) spans the line
    signed_x = [
        m.receiver_x_m - m.source_x_m
        for m in metadata_list
        if m.receiver_x_m is not None and m.source_x_m is not None
    ]
    signed_y = [
        m.receiver_y_m - m.source_y_m
        for m in metadata_list
        if m.receiver_y_m is not None and m.source_y_m is not None
    ]
    x_span = (max(signed_x) - min(signed_x)) if len(signed_x) >= 2 else 0.0
    y_span = (max(signed_y) - min(signed_y)) if len(signed_y) >= 2 else 0.0
    signed_axis = signed_y if y_span > x_span else signed_x
    if (
        sum(1 for d in signed_axis if d < -1e-6) >= 2
        and sum(1 for d in signed_axis if d > 1e-6) >= 2
    ):
        warnings_list.append(
            "Split-spread geometry detected (receivers on both sides of source); 1D single-sided "
            "inversion folds signed offsets into |offset| and may average dipping-layer velocities."
        )

    dead_indices = [m.channel_index for m in metadata_list if m.is_dead]
    if dead_indices:
        if len(dead_indices) == len(metadata_list) and not allow_all_dead:
            raise SeismicValidationError("All traces in the seismic gather are dead (flat/zero).")
        warnings_list.append(
            f"Detected {len(dead_indices)} dead trace(s) at indices: {dead_indices}."
        )

    offsets_arr = np.asarray(offsets_list, dtype=np.float64)
    if not np.all(np.isfinite(offsets_arr)):
        warnings_list.append("One or more traces are missing offset geometry headers.")

    logger.info(
        "seismic_gather_loaded",
        format=file_format,
        n_traces=int(traces_matrix.shape[0]),
        n_samples=int(traces_matrix.shape[1]),
        sampling_rate_hz=ref_sr,
        start_time_s=start_time_s,
        n_dead_traces=len(dead_indices),
    )

    return SeismicGather(
        traces=traces_matrix,
        sampling_rate_hz=ref_sr,
        offsets_m=offsets_arr,
        file_format=file_format,
        source_path=source_path,
        start_time_s=start_time_s,
        trace_metadata=tuple(metadata_list),
        warnings=tuple(warnings_list),
    )


def write_segy(
    gather: SeismicGather,
    output_path: str | Path,
    *,
    coordinate_scale_factor: int = -1000,
) -> Path:
    """Write a `SeismicGather` to a standard IEEE-float SEG-Y file via ObsPy.

    Coordinates are scaled using `coordinate_scale_factor` (default `-1000`, i.e., millimeter
    resolution) so fractional meter offsets round-trip accurately through SEG-Y integer headers.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stream = Stream()
    # SEG-Y rev1 stores sample interval in integer microseconds (uint16 <= 65535).
    dt_microseconds = int(round(gather.dt_s * 1_000_000.0))
    if dt_microseconds <= 0 or dt_microseconds > 65535:
        raise SeismicValidationError(
            f"Sampling interval ({dt_microseconds} us) cannot be encoded in SEG-Y uint16 header."
        )

    inv_multiplier = 1.0 / _segy_coordinate_multiplier(coordinate_scale_factor)
    base_time = UTCDateTime(2026, 1, 1, 0, 0, 0)

    for idx in range(gather.n_traces):
        data_f32 = np.require(gather.traces[idx], dtype=np.float32)
        stats = Stats(
            {
                "sampling_rate": gather.sampling_rate_hz,
                "npts": gather.n_samples,
                "starttime": base_time,
            }
        )
        tr = Trace(data=data_f32, header=stats)
        segy_hdr = SEGYTraceHeader()
        segy_hdr.trace_sequence_number_within_line = idx + 1
        segy_hdr.trace_sequence_number_within_segy_file = idx + 1
        segy_hdr.original_field_record_number = 1
        segy_hdr.trace_number_within_the_original_field_record = idx + 1
        segy_hdr.trace_identification_code = 1  # Seismic data
        segy_hdr.number_of_samples_in_this_trace = gather.n_samples
        segy_hdr.sample_interval_in_ms_for_this_trace = dt_microseconds
        if gather.start_time_s != 0.0:
            segy_hdr.delay_recording_time = int(round(gather.start_time_s * 1000.0))

        offset_m = float(gather.offsets_m[idx])
        if np.isfinite(offset_m):
            segy_hdr.scalar_to_be_applied_to_all_coordinates = coordinate_scale_factor
            segy_hdr.coordinate_units = 1  # Length (meters/feet)
            segy_hdr.source_coordinate_x = 0
            segy_hdr.group_coordinate_x = int(round(offset_m * inv_multiplier))
            dist_attr = (
                "distance_from_center_of_the_source_point_to_the_center_of_the_receiver_group"
            )
            setattr(segy_hdr, dist_attr, int(round(offset_m)))

        tr.stats.segy = {"trace_header": segy_hdr}
        stream.append(tr)

    stream.stats = Stats()
    binary_hdr = SEGYBinaryFileHeader()
    binary_hdr.job_identification_number = 1
    binary_hdr.line_number = 1
    binary_hdr.reel_number = 1
    binary_hdr.number_of_data_traces_per_ensemble = gather.n_traces
    binary_hdr.sample_interval_in_microseconds = dt_microseconds
    binary_hdr.number_of_samples_per_data_trace = gather.n_samples
    binary_hdr.data_sample_format_code = 5  # 4-byte IEEE floating-point
    binary_hdr.measurement_system = 1  # Meters
    stream.stats.binary_file_header = binary_hdr
    stream.stats.textual_file_header = (
        b"C01 STRATASCAN SYNTHETIC/PROCESSED NEAR-SURFACE SEISMIC GATHER".ljust(3200, b" ")
    )

    stream.write(str(out_path), format="SEGY", data_encoding=5, byteorder=">")
    return out_path
