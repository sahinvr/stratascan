"""Pydantic v2 request and response contracts for the decoupled StrataScan FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from stratascan.io.synthetic import WaveletType
from stratascan.modeling.refraction import LayerCountMode, WaveType
from stratascan.picking.ensemble import ConfidenceLevel, PickerMode
from stratascan.preprocessing.filters import DetrendMode, NormalizationMode, NotchMethod
from stratascan.standards.tbdy2018 import SiteSpecialConditions, TBDY2018Report

DataSourceMode = Literal["sample", "synthetic"]
SampleDatasetName = Literal["sample_refraction_24ch", "real_field_seg2"]


class ErrorResponse(BaseModel):
    """Consistent JSON error payload for 400, 422, and 500 responses."""

    model_config = ConfigDict(frozen=True)

    error_code: str
    message: str
    details: Any = None
    request_id: str | None = None


class HealthResponse(BaseModel):
    """Service liveness and ML model readiness response."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok"]
    version: str
    environment: str
    model_loaded: bool
    model_name: str | None = None
    models_loaded: dict[str, bool] = Field(default_factory=dict)


class FilterParams(BaseModel):
    """Configurable preprocessing filter settings."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    detrend_mode: DetrendMode = "linear"
    notch_freq_hz: float | None = Field(default=50.0, gt=0.0)
    notch_harmonics: tuple[int, ...] = Field(default=(1, 3), max_length=8)
    notch_method: NotchMethod = "harmonic"
    bandpass_low_hz: float | None = Field(default=None, gt=0.0)
    bandpass_high_hz: float | None = Field(default=None, gt=0.0)
    bandpass_order: int = Field(default=2, ge=1, le=8)
    zero_phase: bool = False
    normalization: NormalizationMode = "peak"
    agc_window_s: float = Field(default=0.05, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bandpass_bounds(self) -> FilterParams:
        if (
            self.bandpass_low_hz is not None
            and self.bandpass_high_hz is not None
            and self.bandpass_low_hz >= self.bandpass_high_hz
        ):
            raise ValueError("bandpass_low_hz must be strictly less than bandpass_high_hz.")
        return self


class SyntheticPresetParams(BaseModel):
    """Parameters for generating an on-demand synthetic gather via API."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    n_traces: int = Field(default=24, ge=4, le=96)
    near_offset_m: float = Field(default=2.0, ge=0.0)
    receiver_spacing_m: float = Field(default=2.0, gt=0.0)
    sampling_rate_hz: float = Field(default=2000.0, gt=100.0, le=20000.0)
    record_length_s: float = Field(default=0.25, gt=0.05, le=2.0)
    snr_db: float = Field(default=12.0, ge=2.0, le=30.0)
    wavelet_type: WaveletType = "minimum_phase"
    dominant_freq_hz: float = Field(default=60.0, gt=5.0, le=300.0)
    add_mains_hum: bool = True
    mains_hum_ratio: float = Field(default=0.12, ge=0.0, le=1.0)
    apply_far_offset_attenuation: bool = True
    velocities_m_s: list[float] | None = Field(default=None, max_length=10)
    thicknesses_m: list[float] | None = Field(default=None, max_length=10)
    dead_trace_indices: list[int] | None = Field(default=None, max_length=96)
    seed: int = Field(default=2026)

    @model_validator(mode="after")
    def _validate_layer_profile(self) -> SyntheticPresetParams:
        if (self.velocities_m_s is None) != (self.thicknesses_m is None):
            raise ValueError("velocities_m_s and thicknesses_m must be provided together.")
        if self.velocities_m_s is not None and self.thicknesses_m is not None:
            if len(self.velocities_m_s) < 1:
                raise ValueError("velocities_m_s must contain at least one velocity.")
            if len(self.thicknesses_m) != len(self.velocities_m_s) - 1:
                raise ValueError("thicknesses_m length must equal len(velocities_m_s) - 1.")
            if any(v <= 0.0 for v in self.velocities_m_s):
                raise ValueError("All velocities_m_s must be strictly positive.")
            if any(h <= 0.0 for h in self.thicknesses_m):
                raise ValueError("All thicknesses_m must be strictly positive.")
            for i in range(1, len(self.velocities_m_s)):
                if self.velocities_m_s[i] <= self.velocities_m_s[i - 1]:
                    raise ValueError("velocities_m_s must be strictly increasing.")
        if self.dead_trace_indices is not None and any(
            idx < 0 or idx >= self.n_traces for idx in self.dead_trace_indices
        ):
            raise ValueError(f"dead_trace_indices must lie in [0, {self.n_traces - 1}].")
        return self


class PickRequest(BaseModel):
    """Request contract for `POST /api/v1/pick` (JSON or multipart `options`)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    source: DataSourceMode = "sample"
    sample_name: SampleDatasetName = "sample_refraction_24ch"
    wave_type: WaveType = "P"
    picker_mode: PickerMode = "hybrid"
    synthetic: SyntheticPresetParams = Field(default_factory=SyntheticPresetParams)
    filters: FilterParams = Field(default_factory=FilterParams)
    manual_overrides_ms: dict[int, float] = Field(default_factory=dict, max_length=4096)
    muted_traces: list[int] = Field(default_factory=list, max_length=4096)
    include_waveforms: bool = False


class TracePickItem(BaseModel):
    """Per-trace picking summary returned by `/api/v1/pick`."""

    model_config = ConfigDict(frozen=True)

    trace_index: int = Field(ge=0)
    offset_m: float | None
    sta_lta_ms: float | None
    aic_ms: float | None
    ml_ms: float | None
    final_pick_ms: float | None
    confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_level: ConfidenceLevel
    flagged_reason: str | None = None
    local_snr_db: float | None = None
    physics_residual_ms: float | None = None
    is_manual_override: bool = False
    is_muted: bool = False


class PickResponse(BaseModel):
    """Response payload for `POST /api/v1/pick`."""

    model_config = ConfigDict(frozen=True)

    source_name: str
    file_format: str
    n_traces: int
    n_samples: int
    sampling_rate_hz: float
    start_time_s: float = 0.0
    offsets_m: list[float | None]
    dead_trace_indices: list[int]
    corrupted_trace_indices: list[int]
    muted_trace_indices: list[int] = Field(default_factory=list)
    picks: list[TracePickItem]
    warnings: list[str]
    raw_traces: list[list[float]] | None = None
    processed_traces: list[list[float]] | None = None
    ml_probabilities: list[list[float]] | None = None


class SpectrumRequest(BaseModel):
    """Request contract for `POST /api/v1/spectrum`."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    source: DataSourceMode = "sample"
    sample_name: SampleDatasetName = "sample_refraction_24ch"
    wave_type: WaveType = "P"
    synthetic: SyntheticPresetParams = Field(default_factory=SyntheticPresetParams)
    filters: FilterParams = Field(default_factory=FilterParams)
    trace_index: int = Field(default=0, ge=0, le=4095)
    max_freq_hz: float = Field(default=250.0, gt=10.0, le=5000.0)


class SpectrumResponse(BaseModel):
    """Average FFT power spectrum + single-trace STFT spectrogram response."""

    model_config = ConfigDict(frozen=True)

    source_name: str
    sampling_rate_hz: float
    n_traces_used: int
    frequencies_hz: list[float]
    raw_power_db: list[float]
    processed_power_db: list[float]
    dominant_freq_raw_hz: float
    dominant_freq_processed_hz: float
    spectrogram_trace_index: int
    spectrogram_times_ms: list[float]
    spectrogram_frequencies_hz: list[float]
    spectrogram_power_db: list[list[float]]


class ModelRequest(BaseModel):
    """Request contract for `POST /api/v1/model` (refraction model + optional Vs30)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    offsets_m: list[float] = Field(min_length=3, max_length=4096)
    pick_times_ms: list[float | None] = Field(min_length=3, max_length=4096)
    valid_mask: list[bool] | None = Field(default=None, max_length=4096)
    wave_type: WaveType = "P"
    n_layers: LayerCountMode = "auto"
    trigger_delay_s: float | None = Field(default=None, ge=0.0)
    allow_empirical_vs: bool = False
    vp_vs_ratio: float | None = Field(default=None, gt=1.415)
    poisson_ratio: float = Field(default=0.30, ge=0.0, lt=0.495)

    @model_validator(mode="after")
    def _validate_lengths(self) -> ModelRequest:
        if len(self.offsets_m) != len(self.pick_times_ms):
            raise ValueError("offsets_m and pick_times_ms must have identical lengths.")
        if self.valid_mask is not None and len(self.valid_mask) != len(self.offsets_m):
            raise ValueError("valid_mask length must match offsets_m.")
        return self


class ModelLayerSchema(BaseModel):
    """Single modeled layer in `/api/v1/model` response."""

    model_config = ConfigDict(frozen=True)

    layer_index: int
    wave_type: WaveType
    velocity_m_s: float
    thickness_m: float | None
    top_depth_m: float
    bottom_depth_m: float | None
    intercept_time_s: float
    vp_m_s: float | None
    vs_m_s: float | None
    is_measured_vs: bool
    is_empirical_estimate: bool


class Vs30Response(BaseModel):
    """Harmonic-mean Vs30 summary in API responses."""

    model_config = ConfigDict(frozen=True)

    vs30_m_s: float
    resolved_depth_m: float
    extrapolated: bool
    extrapolated_thickness_m: float
    extrapolation_method: str
    is_measured_vs: bool
    is_empirical_estimate: bool
    warnings: list[str]


class ModelResponse(BaseModel):
    """Response payload for `POST /api/v1/model`."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    wave_type: WaveType
    n_layers: int
    resolved_depth_m: float
    trigger_delay_s: float
    crossover_distances_m: list[float] = Field(default_factory=list, max_length=8)
    offsets_m: list[float] = Field(default_factory=list, max_length=4096)
    observed_times_ms: list[float] = Field(default_factory=list, max_length=4096)
    predicted_times_ms: list[float] = Field(default_factory=list, max_length=4096)
    layer_assignments: list[int] = Field(default_factory=list, max_length=4096)
    rmse_ms: float
    mae_ms: float
    r_squared: float
    is_measured_vs: bool
    is_empirical_estimate: bool
    layers: list[ModelLayerSchema] = Field(default_factory=list, max_length=32)
    vs30: Vs30Response | None
    warnings: list[str] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def _validate_curve_lengths(self) -> ModelResponse:
        lens = {len(self.offsets_m), len(self.observed_times_ms), len(self.predicted_times_ms)}
        if (self.offsets_m or self.observed_times_ms or self.predicted_times_ms) and len(lens) > 1:
            raise ValueError(
                "offsets_m, observed_times_ms, and predicted_times_ms must have matching lengths."
            )
        return self


class VsLayerInput(BaseModel):
    """Single shear-wave layer input for `/api/v1/report`."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    thickness_m: float | None = Field(default=None, gt=0.0)
    vs_m_s: float = Field(gt=0.0)


class ReportRequest(BaseModel):
    """Request contract for `POST /api/v1/report` (TBDY 2018 JSON + Markdown report)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    site_id: str | None = Field(default=None, max_length=128)
    vs30_m_s: float | None = Field(default=None, gt=0.0)
    layers: list[VsLayerInput] | None = Field(default=None, max_length=32)
    resolved_depth_m: float = Field(default=30.0, ge=0.0)
    is_measured_vs: bool = True
    is_empirical_estimate: bool = False
    n60_30: float | None = Field(default=None, ge=0.0)
    cu_30_kpa: float | None = Field(default=None, ge=0.0)
    special_conditions: SiteSpecialConditions = Field(default_factory=SiteSpecialConditions)

    @model_validator(mode="after")
    def _validate_source(self) -> ReportRequest:
        if self.vs30_m_s is None and not self.layers:
            raise ValueError("Provide either `vs30_m_s` or non-empty `layers`.")
        return self


class ReportResponse(BaseModel):
    """Response payload for `POST /api/v1/report`."""

    model_config = ConfigDict(frozen=True)

    report: TBDY2018Report
    markdown_summary: str


class PDFReportRequest(BaseModel):
    """Request contract for `POST /api/v1/report/pdf` (printable 1-2 page engineering PDF)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    site_id: str = Field(default="SITE-01", max_length=128)
    source_name: str = Field(default="seismic_gather", max_length=256)
    wave_type: WaveType = "P"
    lang: Literal["en", "tr"] = "en"
    n_traces: int = Field(default=0, ge=0, le=4096)
    n_picked: int = Field(default=0, ge=0, le=4096)
    dead_channels: list[int] = Field(default_factory=list, max_length=4096)
    muted_channels: list[int] = Field(default_factory=list, max_length=4096)
    manual_overrides_count: int = Field(default=0, ge=0, le=4096)
    xai_summary: str = Field(default="", max_length=4000)
    model: ModelResponse | None = None
    tbdy_report: TBDY2018Report | None = None
    n60_30: float | None = Field(default=None, ge=0.0)
    cu_30_kpa: float | None = Field(default=None, ge=0.0)
    special_conditions: SiteSpecialConditions = Field(default_factory=SiteSpecialConditions)
    audit_digest: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{12,64}$")
    seismogram_png_b64: str | None = Field(default=None, max_length=10_000_000)


class ShotPicksInput(BaseModel):
    """Single-shot geophone positions and first-break times (ms) for `.sgt` / SeisImager export."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    shot_x_m: float
    shot_y_m: float = 0.0
    receiver_x_m: list[float] = Field(min_length=1, max_length=4096)
    receiver_y_m: list[float] | None = Field(default=None, max_length=4096)
    pick_times_ms: list[float | None] = Field(min_length=1, max_length=4096)

    @model_validator(mode="after")
    def _validate_lengths(self) -> ShotPicksInput:
        if len(self.receiver_x_m) != len(self.pick_times_ms):
            raise ValueError("receiver_x_m and pick_times_ms must have matching lengths.")
        if self.receiver_y_m is not None and len(self.receiver_y_m) != len(self.receiver_x_m):
            raise ValueError("receiver_y_m must match receiver_x_m length.")
        return self


class ExportPicksRequest(BaseModel):
    """Request contract for `POST /api/v1/interop/export-picks` (`.sgt` or SeisImager)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    format: Literal["sgt", "seisimager"] = "sgt"
    shots: list[ShotPicksInput] = Field(min_length=1, max_length=128)


class ExternalVsImportRequest(BaseModel):
    """Request contract for `POST /api/v1/interop/import-vs-profile` (Geopsy/MASW -> TBDY)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    site_id: str = Field(default="SITE-01", max_length=128)
    source_label: str = Field(default="geopsy_masw_vs", max_length=128)
    profile_text: str = Field(min_length=3, max_length=65536)
    is_measured_vs: bool = True
    is_empirical_estimate: bool = False
    n60_30: float | None = Field(default=None, ge=0.0)
    cu_30_kpa: float | None = Field(default=None, ge=0.0)
    special_conditions: SiteSpecialConditions = Field(default_factory=SiteSpecialConditions)


class ExternalVsImportResponse(BaseModel):
    """Parsed external `Vs(z)` profile + deterministic TBDY 2018 JSON & Markdown report."""

    model_config = ConfigDict(frozen=True)

    detected_format: str
    n_layers: int
    layers: list[VsLayerInput]
    warnings: list[str]
    report: TBDY2018Report
    markdown_summary: str


class SurveyLineShotInput(BaseModel):
    """Single shot along a multi-shot survey line for reciprocal QC & Plus-Minus inversion."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    shot_id: str = Field(min_length=1, max_length=64)
    shot_x_m: float
    receiver_x_m: list[float] = Field(min_length=3, max_length=4096)
    pick_times_ms: list[float | None] = Field(min_length=3, max_length=4096)

    @model_validator(mode="after")
    def _validate_lengths(self) -> SurveyLineShotInput:
        if len(self.receiver_x_m) != len(self.pick_times_ms):
            raise ValueError("receiver_x_m and pick_times_ms must have matching lengths.")
        return self


class SurveyLineRequest(BaseModel):
    """Request contract for `POST /api/v1/model/survey-line`."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    wave_type: WaveType = "P"
    shots: list[SurveyLineShotInput] = Field(min_length=2, max_length=64)
    reciprocal_tolerance_ms: float = Field(default=2.0, gt=0.0, le=50.0)
    run_plus_minus: bool = True
    v1_m_s: float | None = Field(default=None, gt=0.0)


class ReciprocalPairSchema(BaseModel):
    """Reciprocal time QC check result for a pair of shots."""

    model_config = ConfigDict(frozen=True)

    shot_a_id: str
    shot_b_id: str
    shot_a_x_m: float
    shot_b_x_m: float
    t_ab_ms: float
    t_ba_ms: float
    diff_ms: float
    passed: bool


class PlusMinusResponseSchema(BaseModel):
    """Hagedoorn Plus-Minus dipping-layer inversion output."""

    model_config = ConfigDict(frozen=True)

    wave_type: WaveType
    forward_shot_id: str
    reverse_shot_id: str
    v1_m_s: float
    v2_true_m_s: float
    v2_apparent_fwd_m_s: float
    v2_apparent_rev_m_s: float
    estimated_dip_deg: float
    reciprocal_time_ms: float
    reciprocal_diff_ms: float
    geophone_x_m: list[float]
    depth_profile_m: list[float]
    warnings: list[str]


class SurveyLineResponse(BaseModel):
    """Response payload for `POST /api/v1/model/survey-line`."""

    model_config = ConfigDict(frozen=True)

    n_shots: int
    reciprocal_checks: list[ReciprocalPairSchema]
    plus_minus: PlusMinusResponseSchema | None = None
    warnings: list[str] = Field(default_factory=list)
