"""Preprocessing filters and channel quality-control utilities."""

from __future__ import annotations

from stratascan.preprocessing.filters import (
    ChannelQCReport,
    DetrendMode,
    NormalizationMode,
    NotchMethod,
    PreprocessedGather,
    PreprocessingConfig,
    apply_agc,
    bandpass_filter,
    detect_faulty_channels,
    detrend_traces,
    normalize_peak,
    notch_filter,
    preprocess_gather,
)

__all__ = [
    "ChannelQCReport",
    "DetrendMode",
    "NormalizationMode",
    "NotchMethod",
    "PreprocessedGather",
    "PreprocessingConfig",
    "apply_agc",
    "bandpass_filter",
    "detect_faulty_channels",
    "detrend_traces",
    "normalize_peak",
    "notch_filter",
    "preprocess_gather",
]
