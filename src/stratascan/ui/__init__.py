"""Streamlit Seismic Workstation UI components, API client, and i18n."""

from __future__ import annotations

from stratascan.ui.client import APIConnectionError, APIRequestError, StrataScanAPIClient
from stratascan.ui.components import (
    BoundaryProximity,
    HILDeltaSummary,
    build_channel_qc_ribbon_html,
    build_command_header_html,
    build_hil_delta_html,
    build_tbdy_badge_html,
    build_tbdy_gauge_html,
    build_xai_card_html,
    build_xai_picking_summary,
    build_xai_tbdy_summary,
    compute_boundary_proximity,
    compute_hil_delta,
    picks_to_csv,
)
from stratascan.ui.i18n import TRANSLATIONS, Language, t

__all__ = [
    "APIConnectionError",
    "APIRequestError",
    "BoundaryProximity",
    "HILDeltaSummary",
    "Language",
    "StrataScanAPIClient",
    "TRANSLATIONS",
    "build_channel_qc_ribbon_html",
    "build_command_header_html",
    "build_hil_delta_html",
    "build_tbdy_badge_html",
    "build_tbdy_gauge_html",
    "build_xai_card_html",
    "build_xai_picking_summary",
    "build_xai_tbdy_summary",
    "compute_boundary_proximity",
    "compute_hil_delta",
    "picks_to_csv",
    "t",
]
