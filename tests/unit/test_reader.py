"""Unit tests for ObsPy-based SEG-Y and SEG-2 seismic reader and validation."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
from obspy import Stream, Trace
from obspy.core.util.attribdict import AttribDict

from stratascan.io.reader import (
    SeismicGather,
    SeismicIOError,
    SeismicValidationError,
    UnsupportedFormatError,
    detect_seismic_format,
    read_seismic_file,
    stream_to_gather,
    write_segy,
)
from stratascan.io.synthetic import SyntheticConfig, generate_synthetic_gather

SAMPLE_SEGY_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "sample" / "sample_refraction_24ch.sgy"
)


def _write_minimal_seg2(
    path: Path,
    traces: np.ndarray,
    dt_s: float,
    receiver_locations: list[float],
    source_location: float = 0.0,
) -> Path:
    """Write a minimal compliant SEG-2 (Rev 1, little-endian IEEE float32) file for testing."""
    n_traces, n_samples = traces.shape
    pointer_subblock_size = max(4 * n_traces, 4)
    # File descriptor block (32 bytes) + trace pointer sub-block + 2-byte terminator
    file_strings = b"\x00\x00"
    trace_pointers_offset = 32
    first_trace_offset = trace_pointers_offset + pointer_subblock_size + len(file_strings)

    trace_blocks: list[bytes] = []
    trace_offsets: list[int] = []
    current_offset = first_trace_offset

    for idx in range(n_traces):
        strings = [
            f"SAMPLE_INTERVAL {dt_s:.6f}",
            f"CHANNEL_NUMBER {idx + 1}",
            f"RECEIVER_LOCATION {receiver_locations[idx]:.2f}",
            f"SOURCE_LOCATION {source_location:.2f}",
            "DELAY 0.000",
        ]
        # Each SEG-2 free-form string: uint16 length (including length field + null) + ASCII + \0
        str_blob = bytearray()
        for item in strings:
            encoded = item.encode("ascii") + b"\x00"
            str_blob.extend(struct.pack("<H", len(encoded) + 2))
            str_blob.extend(encoded)
        str_blob.extend(struct.pack("<H", 0))  # String block terminator

        # Align block size to 4-byte boundary
        block_size = 32 + len(str_blob)
        pad = (4 - (block_size % 4)) % 4
        str_blob.extend(b"\x00" * pad)
        block_size += pad

        data_bytes = np.asarray(traces[idx], dtype="<f4").tobytes()
        trace_desc = struct.pack(
            "<HHIIB19s",
            0x4422,  # Trace descriptor block ID
            block_size,
            len(data_bytes),
            n_samples,
            4,  # Data format code 4 = 32-bit IEEE float
            b"\x00" * 19,
        )
        trace_offsets.append(current_offset)
        block = trace_desc + bytes(str_blob) + data_bytes
        trace_blocks.append(block)
        current_offset += len(block)

    # File descriptor block (32 bytes)
    file_desc = struct.pack(
        "<HHHHBccBcc18s",
        0x3A55,  # SEG-2 file descriptor magic (little-endian)
        1,  # Revision 1
        pointer_subblock_size,
        n_traces,
        1,  # Size of string terminator
        b"\x00",  # First string terminator char
        b"\x00",  # Second string terminator char (unused)
        2,  # Size of line terminator
        b"\r",  # First line terminator char
        b"\n",  # Second line terminator char
        b"\x00" * 18,
    )
    pointer_bytes = b"".join(struct.pack("<I", off) for off in trace_offsets)
    path.write_bytes(file_desc + pointer_bytes + file_strings + b"".join(trace_blocks))
    return path


def test_detect_seismic_format() -> None:
    """Format detection should handle standard SEG-Y and SEG-2 extensions."""
    assert detect_seismic_format(Path("line01.sgy")) == "SEGY"
    assert detect_seismic_format(Path("LINE01.SEGY")) == "SEGY"
    assert detect_seismic_format(Path("shot01.sg2")) == "SEG2"
    assert detect_seismic_format(Path("shot01.seg2")) == "SEG2"
    assert detect_seismic_format(Path("1001.DAT")) == "SEG2"

    with pytest.raises(UnsupportedFormatError):
        detect_seismic_format(Path("unknown.csv"))


def test_read_sample_segy_file() -> None:
    """Bundled sample SEG-Y file must be <2 MB and load cleanly with valid metadata."""
    assert SAMPLE_SEGY_PATH.exists(), f"Missing sample file: {SAMPLE_SEGY_PATH}"
    assert SAMPLE_SEGY_PATH.stat().st_size < 2 * 1024 * 1024

    gather = read_seismic_file(SAMPLE_SEGY_PATH)
    assert gather.file_format == "SEGY"
    assert gather.n_traces == 24
    assert gather.n_samples == 501
    assert gather.sampling_rate_hz == pytest.approx(2000.0)
    assert gather.dt_s == pytest.approx(0.0005)
    assert gather.has_valid_offsets is True
    assert gather.offsets_m[0] == pytest.approx(2.0)
    assert gather.offsets_m[-1] == pytest.approx(48.0)
    assert gather.dead_trace_indices == (11,)
    assert len(gather.warnings) == 1
    assert "dead trace" in gather.warnings[0].lower()


def test_segy_roundtrip_preserves_fractional_offsets_and_waveforms(tmp_path: Path) -> None:
    """Writing and reading back a SEG-Y gather should preserve waveforms and sub-meter offsets."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=12,
            near_offset_m=1.5,
            receiver_spacing_m=2.25,
            sampling_rate_hz=2000.0,
            record_length_s=0.15,
            snr_db=20.0,
            dead_trace_indices=(5,),
            corrupted_trace_indices=(),
            seed=7,
        )
    )
    out_file = write_segy(syn.gather, tmp_path / "roundtrip.sgy")
    loaded = read_seismic_file(out_file)

    assert loaded.n_traces == syn.gather.n_traces
    assert loaded.n_samples == syn.gather.n_samples
    assert loaded.sampling_rate_hz == pytest.approx(syn.gather.sampling_rate_hz)
    np.testing.assert_allclose(loaded.offsets_m, syn.gather.offsets_m, atol=1e-3)
    np.testing.assert_allclose(loaded.traces, syn.gather.traces, rtol=1e-5, atol=1e-6)
    assert loaded.dead_trace_indices == (5,)


def test_read_seg2_file_end_to_end(tmp_path: Path) -> None:
    """ObsPy SEG-2 reader should load waveforms and extract offset/channel headers."""
    n_traces, n_samples = 6, 200
    dt_s = 0.001
    rng = np.random.default_rng(123)
    data = rng.normal(0.0, 1.0, size=(n_traces, n_samples)).astype(np.float32)
    data[2] = 0.0  # Inject one dead channel
    rx_locs = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]

    seg2_path = _write_minimal_seg2(
        tmp_path / "shot_01.sg2",
        traces=data,
        dt_s=dt_s,
        receiver_locations=rx_locs,
        source_location=0.0,
    )

    gather = read_seismic_file(seg2_path)
    assert gather.file_format == "SEG2"
    assert gather.n_traces == n_traces
    assert gather.n_samples == n_samples
    assert gather.sampling_rate_hz == pytest.approx(1000.0)
    np.testing.assert_allclose(gather.offsets_m, np.array(rx_locs), atol=1e-3)
    assert gather.dead_trace_indices == (2,)
    np.testing.assert_allclose(gather.traces, data.astype(np.float64), rtol=1e-5, atol=1e-6)


def test_stream_to_gather_parses_seg2_string_units() -> None:
    """SEG-2 header strings containing units (e.g. '10.5 m') should parse cleanly."""
    tr0 = Trace(data=np.linspace(0.0, 1.0, 100))
    tr0.stats.sampling_rate = 1000.0
    tr0.stats.seg2 = AttribDict(
        {
            "CHANNEL_NUMBER": "1",
            "RECEIVER_LOCATION": "10.5 m",
            "SOURCE_LOCATION": "2.0 m",
            "DELAY": "0.005 s",
        }
    )
    tr1 = Trace(data=np.linspace(0.0, 2.0, 100))
    tr1.stats.sampling_rate = 1000.0
    tr1.stats.seg2 = AttribDict(
        {
            "CHANNEL_NUMBER": "2",
            "RECEIVER_LOCATION": "15.5 m",
            "SOURCE_LOCATION": "2.0 m",
            "DELAY": "0.005 s",
        }
    )

    gather = stream_to_gather(Stream([tr0, tr1]), file_format="SEG2")
    assert gather.offsets_m[0] == pytest.approx(8.5)
    assert gather.offsets_m[1] == pytest.approx(13.5)
    assert gather.trace_metadata[0].delay_s == pytest.approx(0.005)
    assert gather.trace_metadata[1].channel_number == 2


def test_reader_file_error_handling(tmp_path: Path) -> None:
    """Reader should raise descriptive errors on missing, empty, oversized, or corrupt files."""
    with pytest.raises(FileNotFoundError):
        read_seismic_file(tmp_path / "does_not_exist.sgy")

    with pytest.raises(SeismicIOError):
        read_seismic_file(tmp_path)

    empty_file = tmp_path / "empty.sgy"
    empty_file.write_bytes(b"")
    with pytest.raises(SeismicValidationError, match="empty"):
        read_seismic_file(empty_file)

    corrupt_file = tmp_path / "corrupt.sgy"
    corrupt_file.write_bytes(b"not a valid segy file payload")
    with pytest.raises(SeismicIOError):
        read_seismic_file(corrupt_file)

    with pytest.raises(SeismicValidationError, match="exceeds limit"):
        read_seismic_file(SAMPLE_SEGY_PATH, max_file_size_mb=0.001)


def test_stream_validation_errors() -> None:
    """stream_to_gather should reject empty, mismatched, non-finite, or all-dead streams."""
    with pytest.raises(SeismicValidationError, match="zero traces"):
        stream_to_gather(Stream(), file_format="SEGY")

    # Mismatched sampling rates
    t1 = Trace(data=np.arange(50, dtype=np.float64), header={"sampling_rate": 1000.0})
    t2 = Trace(data=np.arange(50, dtype=np.float64), header={"sampling_rate": 2000.0})
    with pytest.raises(SeismicValidationError, match="sampling rate"):
        stream_to_gather(Stream([t1, t2]), file_format="SEGY")

    # Mismatched sample lengths
    t3 = Trace(data=np.arange(40, dtype=np.float64), header={"sampling_rate": 1000.0})
    with pytest.raises(SeismicValidationError, match="sample count"):
        stream_to_gather(Stream([t1, t3]), file_format="SEGY")

    # NaN sample value
    bad = np.arange(50, dtype=np.float64)
    bad[10] = np.nan
    t_nan = Trace(data=bad, header={"sampling_rate": 1000.0})
    with pytest.raises(SeismicValidationError, match="NaN or infinite"):
        stream_to_gather(Stream([t_nan]), file_format="SEGY")

    # All-dead gather rejected by default, permitted if allow_all_dead=True
    t_dead = Trace(data=np.zeros(50, dtype=np.float64), header={"sampling_rate": 1000.0})
    with pytest.raises(SeismicValidationError, match="All traces"):
        stream_to_gather(Stream([t_dead]), file_format="SEGY")

    allowed = stream_to_gather(Stream([t_dead]), file_format="SEGY", allow_all_dead=True)
    assert allowed.dead_trace_indices == (0,)


def test_seismic_gather_direct_validation() -> None:
    """SeismicGather dataclass should enforce shape and finiteness invariants."""
    with pytest.raises(SeismicValidationError):
        SeismicGather(
            traces=np.ones(10, dtype=np.float64),  # 1D instead of 2D
            sampling_rate_hz=1000.0,
            offsets_m=np.array([1.0]),
            file_format="SYNTHETIC",
        )

    with pytest.raises(SeismicValidationError):
        SeismicGather(
            traces=np.ones((2, 10), dtype=np.float64),
            sampling_rate_hz=-100.0,
            offsets_m=np.array([1.0, 2.0]),
            file_format="SYNTHETIC",
        )


def test_stream_to_gather_trims_uniform_negative_seg2_delay() -> None:
    """Uniform negative SEG-2 DELAY (pre-trigger) should be trimmed so t=0 is shot trigger."""
    fs = 1000.0
    n_samples = 600  # 0.25 s pre-trigger + 0.35 s post-trigger
    data0 = np.zeros(n_samples, dtype=np.float64)
    data0[270] = 1.0  # impulse at 20 ms after shot trigger (index 250)
    data1 = np.zeros(n_samples, dtype=np.float64)
    data1[285] = 1.0  # impulse at 35 ms after shot trigger

    tr0 = Trace(
        data=data0,
        header={
            "sampling_rate": fs,
            "seg2": {
                "CHANNEL_NUMBER": "1",
                "SOURCE_LOCATION": "0.0",
                "RECEIVER_LOCATION": "5.0",
                "DELAY": "-0.250",
            },
        },
    )
    tr1 = Trace(
        data=data1,
        header={
            "sampling_rate": fs,
            "seg2": {
                "CHANNEL_NUMBER": "2",
                "SOURCE_LOCATION": "0.0",
                "RECEIVER_LOCATION": "10.0",
                "DELAY": "-0.250",
            },
        },
    )

    trimmed = stream_to_gather(Stream([tr0, tr1]), file_format="SEG2", trim_pretrigger=True)
    assert trimmed.n_samples == 350
    assert int(np.argmax(trimmed.traces[0])) == 20
    assert int(np.argmax(trimmed.traces[1])) == 35
    assert trimmed.trace_metadata[0].delay_s == pytest.approx(0.0)
    assert any("pre-trigger" in w.lower() for w in trimmed.warnings)

    untrimmed = stream_to_gather(Stream([tr0, tr1]), file_format="SEG2", trim_pretrigger=False)
    assert untrimmed.n_samples == 600
    assert untrimmed.trace_metadata[0].delay_s == pytest.approx(-0.250)


def test_segy_2d_xy_offsets_and_zero_offset_roundtrip(tmp_path: Path) -> None:
    """SEG-Y reader must compute 2D (X,Y) distance and preserve 0.0 m colocated traces."""
    from obspy import UTCDateTime
    from obspy.core.trace import Stats
    from obspy.io.segy.segy import SEGYTraceHeader

    # 1. North-South line along Y axis (X=0)
    traces = []
    for y_val in (0, 5000, 10000, 15000):
        tr = Trace(
            data=np.linspace(0.0, 1.0, 64, dtype=np.float32),
            header=Stats(
                {"sampling_rate": 1000.0, "npts": 64, "starttime": UTCDateTime(2026, 1, 1)}
            ),
        )
        hdr = SEGYTraceHeader()
        hdr.scalar_to_be_applied_to_all_coordinates = -1000
        hdr.source_coordinate_x = 0
        hdr.source_coordinate_y = 0
        hdr.group_coordinate_x = 0
        hdr.group_coordinate_y = y_val
        tr.stats.segy = {"trace_header": hdr}
        traces.append(tr)

    ns_gather = stream_to_gather(Stream(traces), file_format="SEGY")
    np.testing.assert_allclose(ns_gather.offsets_m, [0.0, 5.0, 10.0, 15.0], atol=1e-4)
    assert ns_gather.has_valid_offsets is True

    # 2. write_segy -> read_seismic_file roundtrip starting at 0.0 m
    zero_gather = SeismicGather(
        traces=np.ones((4, 64), dtype=np.float64) * np.arange(64)[np.newaxis, :],
        sampling_rate_hz=1000.0,
        offsets_m=np.array([0.0, 2.0, 4.0, 6.0], dtype=np.float64),
        file_format="SYNTHETIC",
    )
    out = write_segy(zero_gather, tmp_path / "zero_off.sgy")
    reloaded = read_seismic_file(out)
    np.testing.assert_allclose(reloaded.offsets_m, [0.0, 2.0, 4.0, 6.0], atol=1e-3)
    assert reloaded.has_valid_offsets is True


def test_positive_delay_start_time_and_split_spread_warning() -> None:
    """Uniform positive DELAY must populate start_time_s; split-spread must emit warning."""
    fs = 1000.0
    trs: list[Trace] = []
    for idx, rx in enumerate((-10.0, -5.0, 5.0, 10.0)):
        tr = Trace(
            data=np.sin(np.linspace(0.0, 6.0, 100)) + (idx + 1) * 0.1,
            header={
                "sampling_rate": fs,
                "seg2": {
                    "CHANNEL_NUMBER": str(idx + 1),
                    "SOURCE_LOCATION": "0.0",
                    "RECEIVER_LOCATION": str(rx),
                    "DELAY": "0.050",
                },
            },
        )
        trs.append(tr)

    gather = stream_to_gather(Stream(trs), file_format="SEG2")
    assert gather.start_time_s == pytest.approx(0.050)
    assert gather.time_axis_s[0] == pytest.approx(0.050)
    assert gather.time_axis_s[10] == pytest.approx(0.060)
    assert any("positive uniform delay" in w.lower() for w in gather.warnings)
    assert any("split-spread" in w.lower() for w in gather.warnings)


def test_segy_missing_header_y_split_spread_start_time_and_untrimmed_delay(
    tmp_path: Path,
) -> None:
    """Missing all-zero trace headers stay NaN, Y split-spread warns, write_segy keeps DELAY."""
    from obspy import UTCDateTime
    from obspy.core.trace import Stats
    from obspy.io.segy.segy import SEGYTraceHeader

    # 1. Valid siblings + 1 trace with completely unpopulated all-zero SEGYTraceHeader
    traces = []
    for idx, y_off in enumerate((-10000, -5000, 0, 5000, 10000)):
        tr = Trace(
            data=np.linspace(0.0, 1.0, 64, dtype=np.float32) + idx,
            header=Stats(
                {"sampling_rate": 1000.0, "npts": 64, "starttime": UTCDateTime(2026, 1, 1)}
            ),
        )
        hdr = SEGYTraceHeader()
        if idx != 2:
            hdr.scalar_to_be_applied_to_all_coordinates = -1000
            hdr.coordinate_units = 1
            hdr.source_coordinate_x = 0
            hdr.source_coordinate_y = 0
            hdr.group_coordinate_x = 0
            hdr.group_coordinate_y = y_off
        tr.stats.segy = {"trace_header": hdr}
        traces.append(tr)

    y_split = stream_to_gather(Stream(traces), file_format="SEGY")
    assert not np.isfinite(y_split.offsets_m[2])
    assert any("split-spread" in w.lower() for w in y_split.warnings)
    assert any("missing offset geometry" in w.lower() for w in y_split.warnings)

    # 2. write_segy -> read_seismic_file roundtrip preserves positive start_time_s
    delayed = SeismicGather(
        traces=np.ones((4, 64), dtype=np.float64) * np.arange(64)[np.newaxis, :],
        sampling_rate_hz=1000.0,
        offsets_m=np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float64),
        file_format="SYNTHETIC",
        start_time_s=0.050,
    )
    reloaded = read_seismic_file(write_segy(delayed, tmp_path / "delayed.sgy"))
    assert reloaded.start_time_s == pytest.approx(0.050)

    # 3. Untrimmed negative DELAY emits explicit warning
    tr_neg = Trace(
        data=np.sin(np.linspace(0.0, 4.0, 100)),
        header={"sampling_rate": 1000.0, "seg2": {"DELAY": "-0.020", "RECEIVER_LOCATION": "5.0"}},
    )
    untrimmed = stream_to_gather(Stream([tr_neg]), file_format="SEG2", trim_pretrigger=False)
    assert any("not trimmed" in w.lower() for w in untrimmed.warnings)
