"""Seismic I/O readers, writers, and synthetic gather generators."""

from __future__ import annotations

from stratascan.io.interop import (
    ExternalVsProfile,
    ShotPickRecord,
    VsProfileFormat,
    export_seisimager_picks,
    export_sgt_picks,
    parse_external_vs_profile,
)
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
from stratascan.io.session import (
    ProjectSession,
    build_project_session,
    compute_bytes_sha256,
    verify_project_session,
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
    "ExternalVsProfile",
    "LayerModel",
    "ProjectSession",
    "SeismicGather",
    "SeismicIOError",
    "SeismicValidationError",
    "ShotPickRecord",
    "SyntheticConfig",
    "SyntheticGather",
    "TraceMetadata",
    "UnsupportedFormatError",
    "VsProfileFormat",
    "build_project_session",
    "compute_bytes_sha256",
    "compute_refraction_first_breaks",
    "detect_seismic_format",
    "export_seisimager_picks",
    "export_sgt_picks",
    "generate_synthetic_dataset",
    "generate_synthetic_gather",
    "make_minimum_phase_wavelet",
    "make_ricker_wavelet",
    "make_wavelet",
    "parse_external_vs_profile",
    "read_seismic_file",
    "stream_to_gather",
    "verify_project_session",
    "write_segy",
]
