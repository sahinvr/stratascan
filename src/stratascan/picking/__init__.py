"""First-break picking algorithms and result schemas."""

from __future__ import annotations

from stratascan.picking.aic import (
    AICConfig,
    compute_aic_curve,
    pick_gather_aic,
    pick_trace_aic,
)
from stratascan.picking.base import PickResult
from stratascan.picking.sta_lta import (
    CharacteristicFunctionMode,
    PickSelectionMode,
    STALTAConfig,
    compute_characteristic_function,
    compute_sta_lta_curve,
    pick_gather_sta_lta,
    pick_trace_sta_lta,
)

__all__ = [
    "AICConfig",
    "CharacteristicFunctionMode",
    "PickResult",
    "PickSelectionMode",
    "STALTAConfig",
    "compute_aic_curve",
    "compute_characteristic_function",
    "compute_sta_lta_curve",
    "pick_gather_aic",
    "pick_gather_sta_lta",
    "pick_trace_aic",
    "pick_trace_sta_lta",
]
