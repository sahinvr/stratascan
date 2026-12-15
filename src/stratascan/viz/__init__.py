"""Seismic signal visualization and spectral analysis utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from stratascan.viz.spectral import (
    AverageSpectrumResult,
    SpectrogramResult,
    compute_average_fft_spectrum,
    compute_trace_spectrogram,
)
from stratascan.viz.static_plots import (
    CONFIDENCE_COLORS,
    SeismicDisplayConfig,
    SeismicViewMode,
    export_gather_png,
    export_velocity_model_png,
)

if TYPE_CHECKING:
    from stratascan.viz.seismic_plots import (
        plot_average_spectrum,
        plot_seismic_gather,
        plot_single_trace_xai,
        plot_tx_and_velocity_model,
    )

_PLOTLY_EXPORTS = frozenset(
    {
        "plot_average_spectrum",
        "plot_seismic_gather",
        "plot_single_trace_xai",
        "plot_tx_and_velocity_model",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily import Plotly-based figures so headless `[api]` installs stay Plotly-free."""
    if name in _PLOTLY_EXPORTS:
        from stratascan.viz import seismic_plots

        return getattr(seismic_plots, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AverageSpectrumResult",
    "CONFIDENCE_COLORS",
    "SeismicDisplayConfig",
    "SeismicViewMode",
    "SpectrogramResult",
    "compute_average_fft_spectrum",
    "compute_trace_spectrogram",
    "export_gather_png",
    "export_velocity_model_png",
    "plot_average_spectrum",
    "plot_seismic_gather",
    "plot_single_trace_xai",
    "plot_tx_and_velocity_model",
]
