"""First-break picking algorithms, ML features, physics filtering, and hybrid ensemble."""

from __future__ import annotations

from stratascan.picking.aic import (
    AICConfig,
    compute_aic_curve,
    pick_gather_aic,
    pick_trace_aic,
)
from stratascan.picking.base import PickResult
from stratascan.picking.ensemble import (
    ConfidenceLevel,
    EnsembleConfig,
    EnsemblePickResult,
    estimate_local_snr_db,
    pick_gather_ensemble,
)
from stratascan.picking.features import (
    FEATURE_NAMES,
    N_FEATURES,
    extract_trace_features,
    preprocess_dual_phase,
)
from stratascan.picking.ml_picker import (
    DEFAULT_MODEL_PATH,
    LightGBMFirstBreakPicker,
    MLPickerConfig,
    MLPickResult,
    TrainingConfig,
    TrainingSummary,
    train_lightgbm_picker,
)
from stratascan.picking.physics_filter import (
    PhysicsFilterConfig,
    PhysicsFilterResult,
    filter_picks_physics,
)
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
    "ConfidenceLevel",
    "DEFAULT_MODEL_PATH",
    "EnsembleConfig",
    "EnsemblePickResult",
    "FEATURE_NAMES",
    "LightGBMFirstBreakPicker",
    "MLPickResult",
    "MLPickerConfig",
    "N_FEATURES",
    "PickResult",
    "PickSelectionMode",
    "PhysicsFilterConfig",
    "PhysicsFilterResult",
    "STALTAConfig",
    "TrainingConfig",
    "TrainingSummary",
    "compute_aic_curve",
    "compute_characteristic_function",
    "compute_sta_lta_curve",
    "estimate_local_snr_db",
    "extract_trace_features",
    "filter_picks_physics",
    "pick_gather_aic",
    "pick_gather_ensemble",
    "pick_gather_sta_lta",
    "pick_trace_aic",
    "pick_trace_sta_lta",
    "preprocess_dual_phase",
    "train_lightgbm_picker",
]
