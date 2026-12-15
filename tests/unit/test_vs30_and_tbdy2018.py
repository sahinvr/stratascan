"""Unit tests for harmonic-mean Vs30 computation and deterministic TBDY 2018 classification."""

from __future__ import annotations

import json

import numpy as np
import pytest

from stratascan.modeling.refraction import (
    RefractionConfig,
    estimate_vs_from_vp,
    fit_refraction_model,
    forward_refraction_traveltimes,
)
from stratascan.modeling.vs30 import (
    DispersionCurve,
    VsLayer,
    compute_vs30,
    compute_vs30_from_refraction_model,
)
from stratascan.standards.tbdy2018 import (
    SiteSpecialConditions,
    TBDY2018SoilClass,
    build_tbdy2018_report,
    classify_tbdy2018,
    classify_vs30_base,
)


def test_vs30_exact_harmonic_mean_and_truncation_at_30m() -> None:
    """Vs30 must equal 30 / sum(h_i / Vs_i) and cleanly truncate layers deeper than 30 m."""
    layers = [
        VsLayer(thickness_m=10.0, vs_m_s=200.0),
        VsLayer(thickness_m=10.0, vs_m_s=400.0),
        VsLayer(thickness_m=25.0, vs_m_s=800.0),  # Only top 10 m lies within 0-30 m
        VsLayer(thickness_m=None, vs_m_s=2000.0),  # Below 30 m -> must not contribute
    ]
    res = compute_vs30(layers)
    expected_tt = (10.0 / 200.0) + (10.0 / 400.0) + (10.0 / 800.0)
    expected_vs30 = 30.0 / expected_tt

    assert res.vs30_m_s == pytest.approx(expected_vs30, rel=1e-12)
    assert res.extrapolated is False
    assert res.extrapolated_thickness_m == 0.0
    assert res.extrapolation_method == "none"
    assert res.resolved_depth_m == pytest.approx(45.0)
    assert len(res.contributions) == 3
    assert res.contributions[-1].bottom_depth_m == pytest.approx(30.0)
    assert res.warnings == ()


def test_vs30_shallow_profile_extrapolation_flags_and_warnings() -> None:
    """Profiles shallower than 30 m must extrapolate bottom layer and report explicit warnings."""
    # Case 1: finite thicknesses summing to 18 m (< 30 m)
    finite_shallow = [
        VsLayer(thickness_m=6.0, vs_m_s=250.0),
        VsLayer(thickness_m=12.0, vs_m_s=500.0),
    ]
    res_finite = compute_vs30(finite_shallow)
    expected_finite = 30.0 / ((6.0 / 250.0) + (12.0 / 500.0) + (12.0 / 500.0))
    assert res_finite.vs30_m_s == pytest.approx(expected_finite, rel=1e-12)
    assert res_finite.extrapolated is True
    assert res_finite.resolved_depth_m == pytest.approx(18.0)
    assert res_finite.extrapolated_thickness_m == pytest.approx(12.0)
    assert res_finite.extrapolation_method == "bottom_layer_constant"
    assert any("extrapolated" in w.lower() for w in res_finite.warnings)

    # Case 2: refraction-style half-space starting at 12 m depth (< 30 m)
    halfspace_shallow = [
        VsLayer(thickness_m=4.0, vs_m_s=220.0),
        VsLayer(thickness_m=8.0, vs_m_s=480.0),
        VsLayer(thickness_m=None, vs_m_s=900.0),
    ]
    res_hs = compute_vs30(halfspace_shallow)
    expected_hs = 30.0 / ((4.0 / 220.0) + (8.0 / 480.0) + (18.0 / 900.0))
    assert res_hs.vs30_m_s == pytest.approx(expected_hs, rel=1e-12)
    assert res_hs.extrapolated is True
    assert res_hs.resolved_depth_m == pytest.approx(12.0)
    assert res_hs.extrapolated_thickness_m == pytest.approx(18.0)
    assert res_hs.contributions[-1].is_extrapolated is True


def test_vs30_from_refraction_model_enforces_wave_type_integrity() -> None:
    """compute_vs30_from_refraction_model must block raw P-wave Vp and allow measured SH Vs."""
    offsets = np.arange(2.0, 50.0, 2.0, dtype=np.float64)
    t_p, _, _ = forward_refraction_traveltimes(offsets, (500.0, 1600.0), (6.0,))
    p_model = fit_refraction_model(
        offsets, t_p, wave_type="P", config=RefractionConfig(n_layers=2, trigger_delay_s=0.0)
    )

    with pytest.raises(ValueError, match="Cannot compute Vs30 directly from a P-wave"):
        compute_vs30_from_refraction_model(p_model)

    emp_model = estimate_vs_from_vp(p_model, vp_vs_ratio=2.0)
    with pytest.raises(ValueError, match="allow_empirical_vs=True"):
        compute_vs30_from_refraction_model(emp_model)

    emp_vs30 = compute_vs30_from_refraction_model(emp_model, allow_empirical_vs=True)
    assert emp_vs30.is_empirical_estimate is True
    assert emp_vs30.is_measured_vs is False
    assert any("empirical" in w.lower() for w in emp_vs30.warnings)

    t_sh, _, _ = forward_refraction_traveltimes(offsets, (240.0, 720.0), (6.0,))
    sh_model = fit_refraction_model(
        offsets, t_sh, wave_type="SH", config=RefractionConfig(n_layers=2, trigger_delay_s=0.0)
    )
    sh_vs30 = compute_vs30_from_refraction_model(sh_model)
    assert sh_vs30.is_measured_vs is True
    assert sh_vs30.is_empirical_estimate is False
    expected_sh = 30.0 / ((6.0 / 240.0) + (24.0 / 720.0))
    assert sh_vs30.vs30_m_s == pytest.approx(expected_sh, rel=0.02)


def test_dispersion_curve_masw_interface_contract() -> None:
    """DispersionCurve should compute wavelengths and rule-of-thumb max investigation depth."""
    freqs = np.array([5.0, 10.0, 20.0, 40.0], dtype=np.float64)
    vels = np.array([400.0, 300.0, 220.0, 180.0], dtype=np.float64)
    curve = DispersionCurve(frequencies_hz=freqs, phase_velocities_m_s=vels)

    np.testing.assert_allclose(curve.wavelengths_m, np.array([80.0, 30.0, 11.0, 4.5]))
    assert curve.max_investigation_depth_m == pytest.approx(40.0)


@pytest.mark.parametrize(
    ("vs30", "expected_class"),
    [
        # 180 m/s boundary (ZE: < 180, ZD: 180 <= Vs30 <= 360)
        (179.99, TBDY2018SoilClass.ZE),
        (180.00, TBDY2018SoilClass.ZD),
        (180.01, TBDY2018SoilClass.ZD),
        # 360 m/s boundary (ZD: <= 360, ZC: 360 < Vs30 <= 760)
        (359.99, TBDY2018SoilClass.ZD),
        (360.00, TBDY2018SoilClass.ZD),
        (360.01, TBDY2018SoilClass.ZC),
        # 760 m/s boundary (ZC: <= 760, ZB: 760 < Vs30 <= 1500)
        (759.99, TBDY2018SoilClass.ZC),
        (760.00, TBDY2018SoilClass.ZC),
        (760.01, TBDY2018SoilClass.ZB),
        # 1500 m/s boundary (ZB: <= 1500, ZA: > 1500)
        (1499.99, TBDY2018SoilClass.ZB),
        (1500.00, TBDY2018SoilClass.ZB),
        (1500.01, TBDY2018SoilClass.ZA),
    ],
)
def test_tbdy2018_exact_boundary_thresholds(
    vs30: float,
    expected_class: TBDY2018SoilClass,
) -> None:
    """TBDY 2018 classification must be exact at 180, 360, 760, and 1500 m/s boundaries."""
    assert classify_vs30_base(vs30) == expected_class
    result = classify_tbdy2018(vs30)
    assert result.soil_class == expected_class
    assert result.base_vs30_class == expected_class
    assert result.requires_site_specific_study is False


def test_tbdy2018_zf_special_conditions_and_ze_soft_clay_rule() -> None:
    """ZF triggers must override Vs30 class; ZE soft-clay rule must upgrade >3 m soft clay."""
    # Liquefaction triggers ZF even when Vs30 falls in ZC
    res_liq = classify_tbdy2018(
        450.0,
        special_conditions=SiteSpecialConditions(liquefaction_potential=True),
    )
    assert res_liq.soil_class == TBDY2018SoilClass.ZF
    assert res_liq.base_vs30_class == TBDY2018SoilClass.ZC
    assert res_liq.requires_site_specific_study is True
    assert len(res_liq.zf_triggers) == 1

    # Boundary non-triggers for ZF thicknesses (strictly greater than 3, 8, 35 m)
    res_border = classify_tbdy2018(
        500.0,
        special_conditions=SiteSpecialConditions(
            peat_or_organic_clay_thickness_m=3.0,
            high_plasticity_clay_thickness_m=8.0,
            very_thick_soft_clay_thickness_m=35.0,
        ),
    )
    assert res_border.soil_class == TBDY2018SoilClass.ZC
    assert res_border.requires_site_specific_study is False

    # Strictly above thickness thresholds -> ZF with multiple triggers
    res_thick = classify_tbdy2018(
        500.0,
        special_conditions=SiteSpecialConditions(
            peat_or_organic_clay_thickness_m=3.5,
            high_plasticity_clay_thickness_m=8.5,
        ),
    )
    assert res_thick.soil_class == TBDY2018SoilClass.ZF
    assert len(res_thick.zf_triggers) == 2

    # ZE soft-clay rule (>3 m, PI>20, w>=40%, cu<25 kPa) upgrades ZD -> ZE
    res_ze = classify_tbdy2018(
        220.0,
        special_conditions=SiteSpecialConditions(
            soft_clay_thickness_m=4.0,
            soft_clay_plasticity_index=25.0,
            soft_clay_water_content_pct=45.0,
            soft_clay_undrained_shear_kpa=20.0,
        ),
    )
    assert res_ze.soil_class == TBDY2018SoilClass.ZE
    assert res_ze.base_vs30_class == TBDY2018SoilClass.ZD
    assert res_ze.ze_soft_clay_triggered is True


def test_tbdy2018_report_pydantic_schema_and_compliance_status() -> None:
    """build_tbdy2018_report should serialize cleanly to JSON and reflect compliance status."""
    vs30_full = compute_vs30(
        [
            VsLayer(thickness_m=10.0, vs_m_s=300.0),
            VsLayer(thickness_m=20.0, vs_m_s=600.0),
        ]
    )
    report = build_tbdy2018_report(vs30_full, site_id="ANK-01")
    assert report.site_id == "ANK-01"
    assert report.classification.soil_class == TBDY2018SoilClass.ZC
    assert report.code_compliance_status == "measured_vs_full_30m_compliant"
    assert report.extrapolated_to_30m is False
    assert len(report.layers) == 2

    parsed = json.loads(report.model_dump_json())
    assert parsed["classification"]["soil_class"] == "ZC"
    assert parsed["vs30_m_s"] == pytest.approx(vs30_full.vs30_m_s)

    # Empirical estimate must be clearly stamped non-code-compliant
    vs30_emp = compute_vs30(
        [VsLayer(thickness_m=12.0, vs_m_s=320.0), VsLayer(thickness_m=None, vs_m_s=700.0)],
        is_measured_vs=False,
        is_empirical_estimate=True,
    )
    emp_report = build_tbdy2018_report(vs30_emp)
    assert emp_report.code_compliance_status == "preliminary_empirical_estimate_not_code_compliant"
    assert emp_report.is_empirical_vs_estimate is True
    assert emp_report.extrapolated_to_30m is True
    assert len(emp_report.warnings) >= 2
    assert any("(N60)30" in w and "(cu)30" in w for w in emp_report.warnings)

    # ZF + empirical must produce dedicated combined non-compliant status
    zf_emp_report = build_tbdy2018_report(
        vs30_emp,
        special_conditions=SiteSpecialConditions(liquefaction_potential=True),
    )
    assert (
        zf_emp_report.code_compliance_status
        == "requires_site_specific_study_zf_and_empirical_not_code_compliant"
    )

    # Shallow extrapolation (> 5 m or <= 760 m/s) vs minor bedrock extrap (<= 5 m, > 760 m/s)
    vs30_shallow_extrap = compute_vs30(
        [VsLayer(thickness_m=18.0, vs_m_s=350.0), VsLayer(thickness_m=None, vs_m_s=650.0)]
    )
    shallow_rep = build_tbdy2018_report(vs30_shallow_extrap)
    assert (
        shallow_rep.code_compliance_status
        == "preliminary_shallow_extrapolation_not_code_compliant"
    )

    vs30_minor_bedrock = compute_vs30(
        [
            VsLayer(thickness_m=12.0, vs_m_s=280.0),
            VsLayer(thickness_m=14.0, vs_m_s=500.0),
            VsLayer(thickness_m=None, vs_m_s=850.0),
        ]
    )
    bedrock_rep = build_tbdy2018_report(vs30_minor_bedrock)
    assert bedrock_rep.code_compliance_status == "measured_vs_with_minor_bedrock_extrapolation"


def test_tbdy2018_very_thick_clay_requires_cu_lt_50_kpa() -> None:
    """TBDY >35 m clay ZF rule depends on cu < 50 kPa or verification note when unmeasured."""
    # cu not provided -> triggers ZF with verification note
    res_unmeasured = classify_tbdy2018(
        260.0,
        special_conditions=SiteSpecialConditions(very_thick_soft_clay_thickness_m=40.0),
    )
    assert res_unmeasured.soil_class == TBDY2018SoilClass.ZF
    assert any("cu < 50 kPa" in tr for tr in res_unmeasured.zf_triggers)

    # cu < 50 kPa -> triggers ZF
    res_soft = classify_tbdy2018(
        260.0,
        special_conditions=SiteSpecialConditions(
            very_thick_soft_clay_thickness_m=40.0,
            very_thick_soft_clay_cu_kpa=35.0,
        ),
    )
    assert res_soft.soil_class == TBDY2018SoilClass.ZF


def test_tbdy2018_missing_soft_clay_cu_emits_warning() -> None:
    """Soft clay > 3 m with PI > 20, w >= 40% and cu=None should emit explicit cu warning."""
    vs30 = compute_vs30([VsLayer(thickness_m=30.0, vs_m_s=240.0)])
    rep = build_tbdy2018_report(
        vs30,
        special_conditions=SiteSpecialConditions(
            soft_clay_thickness_m=4.5,
            soft_clay_plasticity_index=25.0,
            soft_clay_water_content_pct=45.0,
            soft_clay_undrained_shear_kpa=None,
        ),
    )
    assert any("cu < 25 kPa" in w for w in rep.warnings)

    # cu >= 50 kPa -> stiff clay, does NOT trigger ZF
    res_stiff = classify_tbdy2018(
        260.0,
        special_conditions=SiteSpecialConditions(
            very_thick_soft_clay_thickness_m=40.0,
            very_thick_soft_clay_cu_kpa=65.0,
        ),
    )
    assert res_stiff.soil_class == TBDY2018SoilClass.ZD
    assert res_stiff.requires_site_specific_study is False
