"""Seismic I/O readers, writers, and synthetic gather generators."""

from __future__ import annotations

from stratascan.io.reader import (
    SeismicGather,
    SeismicIOError,
    SeismicValidationError,
    TraceMetadata,
    UnsupportedFormatError,
    detect_seismic_format,
    read_seismic_file,
    stream_to_gather,
    write_segy,
)
from stratascan.io.synthetic import (
    LayerModel,
    SyntheticConfig,
    SyntheticGather,
    compute_refraction_first_breaks,
    generate_synthetic_dataset,
    generate_synthetic_gather,
    make_minimum_phase_wavelet,
    make_ricker_wavelet,
    make_wavelet,
)

__all__ = [
    "LayerModel",
    "SeismicGather",
    "SeismicIOError",
    "SeismicValidationError",
    "SyntheticConfig",
    "SyntheticGather",
    "TraceMetadata",
    "UnsupportedFormatError",
    "compute_refraction_first_breaks",
    "detect_seismic_format",
    "generate_synthetic_dataset",
    "generate_synthetic_gather",
    "make_minimum_phase_wavelet",
    "make_ricker_wavelet",
    "make_wavelet",
    "read_seismic_file",
    "stream_to_gather",
    "write_segy",
]
