"""Deterministic TBDY 2018 (Table 16.1) local soil classification and report schema.

Implements exact Turkish Building Earthquake Code (TBDY 2018) site class thresholds:
- ZA: Vs30 > 1500 m/s
- ZB: 760 < Vs30 <= 1500 m/s
- ZC: 360 < Vs30 <= 760 m/s
- ZD: 180 <= Vs30 <= 360 m/s
- ZE: Vs30 < 180 m/s (or >3 m soft clay with PI > 20, w >= 40%, cu < 25 kPa)
- ZF: Special soils requiring site-specific geotechnical investigation & response analysis
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from stratascan.modeling.refraction import RefractionModel
from stratascan.modeling.vs30 import Vs30Result


class TBDY2018SoilClass(StrEnum):
    """TBDY 2018 Table 16.1 local site classes."""

    ZA = "ZA"
    ZB = "ZB"
    ZC = "ZC"
    ZD = "ZD"
    ZE = "ZE"
    ZF = "ZF"


SOIL_CLASS_METADATA: dict[TBDY2018SoilClass, tuple[str, str, str]] = {
    TBDY2018SoilClass.ZA: (
        "Vs30 > 1500 m/s",
        "Sağlam, sert kayalar",
        "Hard, intact rock",
    ),
    TBDY2018SoilClass.ZB: (
        "760 < Vs30 <= 1500 m/s",
        "Az ayrışmış, orta sağlam kayalar",
        "Slightly weathered, moderately hard rock",
    ),
    TBDY2018SoilClass.ZC: (
        "360 < Vs30 <= 760 m/s",
        "Çok sıkı kum, çakıl ve sert kil tabakaları veya ayrışmış, çok çatlaklı zayıf kayalar",
        "Very dense sand, gravel, and hard clay or weathered, fractured weak rock",
    ),
    TBDY2018SoilClass.ZD: (
        "180 <= Vs30 <= 360 m/s",
        "Orta sıkı - sıkı kum, çakıl veya çok katı kil tabakaları",
        "Medium-dense to dense sand, gravel, or very stiff clay",
    ),
    TBDY2018SoilClass.ZE: (
        "Vs30 < 180 m/s",
        "Gevşek kum, çakıl veya yumuşak - katı kil tabakaları",
        "Loose sand, gravel, or soft to stiff clay",
    ),
    TBDY2018SoilClass.ZF: (
        "Sahaya özel araştırma gerekir (TBDY 2018 Tablo 16.1)",
        "Sahaya özel araştırma ve değerlendirme gerektiren zeminler",
        "Soils requiring site-specific geotechnical investigation and dynamic response analysis",
    ),
}


class SiteSpecialConditions(BaseModel):
    """Special geotechnical flags from TBDY 2018 Table 16.1 triggering ZE or ZF."""

    model_config = ConfigDict(frozen=True)

    # ZF triggers (TBDY 2018 Table 16.1)
    liquefaction_potential: bool = False
    collapsible_or_sensitive_clay: bool = False
    peat_or_organic_clay_thickness_m: float = Field(default=0.0, ge=0.0)
    high_plasticity_clay_thickness_m: float = Field(default=0.0, ge=0.0)  # PI > 50
    very_thick_soft_clay_thickness_m: float = Field(default=0.0, ge=0.0)  # > 35 m
    very_thick_soft_clay_cu_kpa: float | None = Field(default=None, ge=0.0)  # cu < 50 kPa
    requires_site_specific_study_override: bool = False

    # ZE soft-clay criterion (thickness > 3 m with PI > 20, w >= 40%, cu < 25 kPa)
    soft_clay_thickness_m: float = Field(default=0.0, ge=0.0)
    soft_clay_plasticity_index: float | None = Field(default=None, ge=0.0)
    soft_clay_water_content_pct: float | None = Field(default=None, ge=0.0)
    soft_clay_undrained_shear_kpa: float | None = Field(default=None, ge=0.0)

    def evaluate_zf_triggers(self) -> tuple[str, ...]:
        """Return deterministic list of active ZF trigger rationales."""
        triggers: list[str] = []
        if self.liquefaction_potential:
            triggers.append(
                "Liquefaction potential under seismic loading (TBDY 2018 Table 16.1 ZF)."
            )
        if self.collapsible_or_sensitive_clay:
            triggers.append(
                "Collapsible, weakly cemented, or highly sensitive clay prone to failure (ZF)."
            )
        if self.peat_or_organic_clay_thickness_m > 3.0:
            triggers.append(
                f"Peat or high-organic-content clay thickness "
                f"({self.peat_or_organic_clay_thickness_m:.2f} m > 3.0 m)."
            )
        if self.high_plasticity_clay_thickness_m > 8.0:
            triggers.append(
                f"High-plasticity (PI > 50) clay thickness "
                f"({self.high_plasticity_clay_thickness_m:.2f} m > 8.0 m)."
            )
        if self.very_thick_soft_clay_thickness_m > 35.0:
            if self.very_thick_soft_clay_cu_kpa is None:
                triggers.append(
                    "Very thick clay (> 35.0 m: "
                    f"{self.very_thick_soft_clay_thickness_m:.2f} m); "
                    "cu < 50 kPa laboratory verification required for TBDY 2018 ZF rule."
                )
            elif self.very_thick_soft_clay_cu_kpa < 50.0:
                triggers.append(
                    "Very thick soft-to-medium stiff clay "
                    f"({self.very_thick_soft_clay_thickness_m:.2f} m > 35.0 m, "
                    f"cu = {self.very_thick_soft_clay_cu_kpa:.1f} kPa < 50.0 kPa)."
                )
        if self.requires_site_specific_study_override:
            triggers.append("Explicit site-specific investigation override flagged (ZF).")
        return tuple(triggers)

    def triggers_ze_soft_clay(self) -> bool:
        """Check TBDY 2018 Table 16.1 ZE soft-clay override (>3 m, PI>20, w>=40%, cu<25 kPa)."""
        if self.soft_clay_thickness_m <= 3.0:
            return False
        if (
            self.soft_clay_plasticity_index is None
            or self.soft_clay_water_content_pct is None
            or self.soft_clay_undrained_shear_kpa is None
        ):
            return False
        return (
            self.soft_clay_plasticity_index > 20.0
            and self.soft_clay_water_content_pct >= 40.0
            and self.soft_clay_undrained_shear_kpa < 25.0
        )


class TBDY2018Classification(BaseModel):
    """Deterministic TBDY 2018 site classification result."""

    model_config = ConfigDict(frozen=True)

    soil_class: TBDY2018SoilClass
    base_vs30_class: TBDY2018SoilClass
    vs30_m_s: float = Field(gt=0.0)
    vs30_threshold_rule: str
    description_tr: str
    description_en: str
    requires_site_specific_study: bool
    zf_triggers: tuple[str, ...] = ()
    ze_soft_clay_triggered: bool = False
    warnings: tuple[str, ...] = ()


class LayerSummarySchema(BaseModel):
    """Serializable velocity-layer entry for geotechnical reports."""

    model_config = ConfigDict(frozen=True)

    layer_index: int = Field(ge=1)
    top_depth_m: float = Field(ge=0.0)
    bottom_depth_m: float | None = Field(default=None, ge=0.0)
    thickness_m: float | None = Field(default=None, gt=0.0)
    vp_m_s: float | None = Field(default=None, gt=0.0)
    vs_m_s: float | None = Field(default=None, gt=0.0)
    is_measured_vs: bool = False
    is_empirical_estimate: bool = False


class TBDY2018Report(BaseModel):
    """Structured, code-auditable TBDY 2018 geotechnical site classification report."""

    model_config = ConfigDict(frozen=True)

    standard: str = "TBDY 2018 (Table 16.1)"
    generated_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    site_id: str | None = None
    classification: TBDY2018Classification
    vs30_m_s: float = Field(gt=0.0)
    resolved_depth_m: float = Field(ge=0.0)
    extrapolated_to_30m: bool
    extrapolated_thickness_m: float = Field(ge=0.0)
    extrapolation_method: str
    is_measured_vs: bool
    is_empirical_vs_estimate: bool
    code_compliance_status: str
    layers: tuple[LayerSummarySchema, ...] = ()
    warnings: tuple[str, ...] = ()


def classify_vs30_base(vs30_m_s: float) -> TBDY2018SoilClass:
    """Map a strictly positive `Vs30` (m/s) value to its base TBDY 2018 class (ZA-ZE)."""
    if not (vs30_m_s > 0.0) or vs30_m_s == float("inf"):
        raise ValueError(f"vs30_m_s must be finite and strictly positive, got {vs30_m_s}.")

    if vs30_m_s > 1500.0:
        return TBDY2018SoilClass.ZA
    if vs30_m_s > 760.0:
        return TBDY2018SoilClass.ZB
    if vs30_m_s > 360.0:
        return TBDY2018SoilClass.ZC
    if vs30_m_s >= 180.0:
        return TBDY2018SoilClass.ZD
    return TBDY2018SoilClass.ZE


def classify_tbdy2018(
    vs30_m_s: float,
    *,
    special_conditions: SiteSpecialConditions | None = None,
) -> TBDY2018Classification:
    """Deterministically classify local soil class (ZA-ZF) per TBDY 2018 Table 16.1."""
    base_class = classify_vs30_base(vs30_m_s)
    conditions = special_conditions if special_conditions is not None else SiteSpecialConditions()

    zf_triggers = conditions.evaluate_zf_triggers()
    ze_soft_clay = conditions.triggers_ze_soft_clay()
    warnings_list: list[str] = []

    if zf_triggers:
        final_class = TBDY2018SoilClass.ZF
        requires_study = True
        warnings_list.append(
            "Site classified as ZF: site-specific geotechnical investigation and "
            "dynamic response analysis are mandatory under TBDY 2018."
        )
    elif ze_soft_clay and base_class != TBDY2018SoilClass.ZE:
        final_class = TBDY2018SoilClass.ZE
        requires_study = False
        warnings_list.append(
            f"Upgraded from {base_class.value} to ZE due to >3 m soft clay layer "
            "(PI > 20, w >= 40%, cu < 25 kPa)."
        )
    else:
        final_class = base_class
        requires_study = False

    rule, desc_tr, desc_en = SOIL_CLASS_METADATA[final_class]
    return TBDY2018Classification(
        soil_class=final_class,
        base_vs30_class=base_class,
        vs30_m_s=float(vs30_m_s),
        vs30_threshold_rule=rule,
        description_tr=desc_tr,
        description_en=desc_en,
        requires_site_specific_study=requires_study,
        zf_triggers=zf_triggers,
        ze_soft_clay_triggered=ze_soft_clay,
        warnings=tuple(warnings_list),
    )


def build_tbdy2018_report(
    vs30_result: Vs30Result,
    *,
    special_conditions: SiteSpecialConditions | None = None,
    refraction_model: RefractionModel | None = None,
    site_id: str | None = None,
) -> TBDY2018Report:
    """Build a complete, auditable Pydantic `TBDY2018Report` from a `Vs30Result`."""
    classification = classify_tbdy2018(
        vs30_result.vs30_m_s,
        special_conditions=special_conditions,
    )

    warnings_list: list[str] = list(vs30_result.warnings)
    for w in classification.warnings:
        if w not in warnings_list:
            warnings_list.append(w)

    if special_conditions is not None and (
        special_conditions.soft_clay_thickness_m > 3.0
        and special_conditions.soft_clay_plasticity_index is not None
        and special_conditions.soft_clay_plasticity_index > 20.0
        and special_conditions.soft_clay_water_content_pct is not None
        and special_conditions.soft_clay_water_content_pct >= 40.0
        and special_conditions.soft_clay_undrained_shear_kpa is None
    ):
        missing_cu_warn = (
            "Soft clay > 3.0 m with PI > 20 and w >= 40% lacks undrained shear strength (cu); "
            "laboratory cu < 25 kPa verification is required to rule out TBDY 2018 ZE."
        )
        if missing_cu_warn not in warnings_list:
            warnings_list.append(missing_cu_warn)

    scope_warning = (
        "TBDY 2018 Table 16.1 classification is computed from surface seismic (Vs)30 only; "
        "borehole (N60)30 and (cu)30 criteria remain outside surface seismic scope and "
        "must be verified when geotechnical boring data is available."
    )
    if scope_warning not in warnings_list:
        warnings_list.append(scope_warning)

    is_empirical = vs30_result.is_empirical_estimate or not vs30_result.is_measured_vs
    bottom_vs = vs30_result.contributions[-1].vs_m_s if vs30_result.contributions else 0.0

    if classification.requires_site_specific_study and is_empirical:
        compliance_status = "requires_site_specific_study_zf_and_empirical_not_code_compliant"
    elif classification.requires_site_specific_study:
        compliance_status = "requires_site_specific_study_zf"
    elif is_empirical:
        compliance_status = "preliminary_empirical_estimate_not_code_compliant"
    elif vs30_result.extrapolated:
        if vs30_result.extrapolated_thickness_m > 5.0 or bottom_vs <= 760.0:
            compliance_status = "preliminary_shallow_extrapolation_not_code_compliant"
        else:
            compliance_status = "measured_vs_with_minor_bedrock_extrapolation"
    else:
        compliance_status = "measured_vs_full_30m_compliant"

    layers_summary: list[LayerSummarySchema] = []
    if refraction_model is not None:
        for layer in refraction_model.layers:
            layers_summary.append(
                LayerSummarySchema(
                    layer_index=layer.layer_index,
                    top_depth_m=layer.top_depth_m,
                    bottom_depth_m=layer.bottom_depth_m,
                    thickness_m=layer.thickness_m,
                    vp_m_s=layer.vp_m_s,
                    vs_m_s=layer.vs_m_s,
                    is_measured_vs=layer.is_measured_vs,
                    is_empirical_estimate=layer.is_empirical_estimate,
                )
            )
    else:
        for contrib in vs30_result.contributions:
            layers_summary.append(
                LayerSummarySchema(
                    layer_index=contrib.layer_index,
                    top_depth_m=contrib.top_depth_m,
                    bottom_depth_m=contrib.bottom_depth_m,
                    thickness_m=contrib.thickness_used_m,
                    vs_m_s=contrib.vs_m_s,
                    is_measured_vs=vs30_result.is_measured_vs,
                    is_empirical_estimate=vs30_result.is_empirical_estimate,
                )
            )

    return TBDY2018Report(
        site_id=site_id,
        classification=classification,
        vs30_m_s=vs30_result.vs30_m_s,
        resolved_depth_m=vs30_result.resolved_depth_m,
        extrapolated_to_30m=vs30_result.extrapolated,
        extrapolated_thickness_m=vs30_result.extrapolated_thickness_m,
        extrapolation_method=vs30_result.extrapolation_method,
        is_measured_vs=vs30_result.is_measured_vs,
        is_empirical_vs_estimate=vs30_result.is_empirical_estimate,
        code_compliance_status=compliance_status,
        layers=tuple(layers_summary),
        warnings=tuple(warnings_list),
    )
