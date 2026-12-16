"""Printable bilingual (EN / TR) geotechnical & seismic PDF engineering report generator.

Uses pure-Python `fpdf2` paired with Matplotlib's bundled `DejaVuSans` TrueType fonts
so full Unicode Turkish characters (`ş, ğ, ı, İ, ö, ü, ç`) render crisply on macOS and
Linux containers with zero native C/Cairo/Pango dependencies.
"""

from __future__ import annotations

import io
import logging
import re
import struct
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import matplotlib
from fpdf import FPDF

from stratascan import __version__
from stratascan.standards.tbdy2018 import TBDY2018Report

logging.getLogger("fontTools").setLevel(logging.WARNING)
logging.getLogger("fontTools.subset").setLevel(logging.WARNING)

ReportLanguage = Literal["en", "tr"]

_CLASS_RGB: dict[str, tuple[int, int, int]] = {
    "ZA": (6, 95, 70),
    "ZB": (4, 120, 87),
    "ZC": (29, 78, 216),
    "ZD": (180, 83, 9),
    "ZE": (185, 28, 28),
    "ZF": (153, 27, 27),
}


@dataclass(frozen=True)
class PDFReportLayer:
    """Velocity-depth layer row for PDF tabular rendering."""

    layer_index: int
    top_depth_m: float
    bottom_depth_m: float | None
    thickness_m: float | None
    velocity_m_s: float
    wave_type: str = "P"
    vs_m_s: float | None = None
    is_measured_vs: bool = False
    is_empirical_estimate: bool = False


@dataclass(frozen=True)
class PDFReportInput:
    """Complete structured payload for generating a 1-2 page engineering PDF report."""

    site_id: str = "SITE-01"
    source_name: str = "seismic_gather"
    wave_type: str = "P"
    lang: ReportLanguage = "en"
    n_traces: int = 0
    n_picked: int = 0
    dead_channels: tuple[int, ...] = ()
    muted_channels: tuple[int, ...] = ()
    manual_overrides_count: int = 0
    rmse_ms: float | None = None
    r_squared: float | None = None
    layers: tuple[PDFReportLayer, ...] = ()
    tbdy_report: TBDY2018Report | None = None
    xai_summary: str = ""
    warnings: tuple[str, ...] = ()
    seismogram_png: bytes | None = None
    velocity_png: bytes | None = None
    unverified_client_report: bool = False
    audit_digest: str | None = None
    generated_at_utc: str = field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    )


def _dejavu_font_paths() -> tuple[Path, Path]:
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    regular = font_dir / "DejaVuSans.ttf"
    bold = font_dir / "DejaVuSans-Bold.ttf"
    if not regular.exists() or not bold.exists():
        raise FileNotFoundError(f"Bundled Matplotlib DejaVuSans fonts not found in {font_dir}.")
    return regular, bold


class _StrataScanPDF(FPDF):
    """Custom FPDF subclass with clean technical footer and Unicode DejaVu typography."""

    def __init__(
        self,
        *,
        lang: ReportLanguage,
        generated_at: str,
        audit_digest: str | None = None,
    ) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self._lang = lang
        self._audit_digest = audit_digest
        _ = generated_at
        reg_path, bold_path = _dejavu_font_paths()
        self.add_font("DejaVu", "", str(reg_path))
        self.add_font("DejaVu", "B", str(bold_path))
        self.set_auto_page_break(auto=True, margin=15.0)
        self.set_margins(left=12.0, top=12.0, right=12.0)

    def footer(self) -> None:
        self.set_y(-11.0)
        self.set_draw_color(203, 213, 225)
        self.line(12.0, self.get_y(), 198.0, self.get_y())
        self.set_y(-9.5)
        self.set_font("DejaVu", "", 7.5)
        self.set_text_color(100, 116, 139)
        footer_left = (
            f"StrataScan v{__version__} · Deterministik Yakın-Yüzey Sismik ve TBDY 2018 Raporu"
            if self._lang == "tr"
            else (
                f"StrataScan v{__version__} · Deterministic Near-Surface Seismic & "
                "TBDY 2018 Report"
            )
        )
        if self._audit_digest:
            safe_dig = _safe_text(self._audit_digest[:12])
            footer_left = f"{footer_left} · Audit SHA256:{safe_dig}"
        self.cell(150.0, 5.0, footer_left, align="L")
        page_lbl = (
            f"Sayfa {self.page_no()}/{{nb}}"
            if self._lang == "tr"
            else f"Page {self.page_no()}/{{nb}}"
        )
        self.cell(41.0, 5.0, page_lbl, align="R")


def _labels(lang: ReportLanguage) -> dict[str, str]:
    if lang == "tr":
        return {
            "banner_title": "STRATASCAN · SİSMİK KIRILMA & GEOTEKNİK RAPOR",
            "site": "Saha Kodu",
            "dataset": "Veri Seti",
            "wave": "Dalga Tipi",
            "date": "Tarih",
            "tbdy_title": "TBDY 2018 YEREL ZEMİN SINIFI (TABLO 16.1)",
            "p_guard_title": "P-DALGASI (Vp) KIRILMA ÖZETİ — TBDY 2018 Vs30 UYGULANAMAZ",
            "p_guard_body": (
                "Bu kayıt yalnızca P-dalgası (Vp) kırılma hızı içerir. SPEC 5.1 jeofizik bütünlük "
                "kuralı gereği Vp değerleri doğrudan Vs30 veya resmi TBDY 2018 zemin sınıfına "
                "aktarılmaz. Yönetmeliğe tam uyumlu sınıf için SH kayma dalgası veya MASW verisi "
                "kullanılmalıdır."
            ),
            "empirical_warn": (
                "UYARI: Vs değerleri Vp'den ampirik olarak tahmin edilmiştir (is_empirical_estimate"
                "=True). Bu sonuç yalnızca ön değerlendirme amaçlıdır; TBDY 2018 resmi tasarım "
                "raporlarında kullanılamaz."
            ),
            "unverified_warn": (
                "İSTEMCİ KAYNAKLI (DOĞRULANMAMIŞ MODEL): Ham tabaka hız modeli sunulmadığı için "
                "sunucu Vs30 katman tutarlılığını bağımsız olarak doğrulayamamıştır."
            ),
            "zf_warn": (
                "ZORUNLU ÖZEL ARAŞTIRMA (ZF): TBDY 2018 Bölüm 16.4 gereği sahaya özel "
                "geoteknik ve dinamik zemin davranış analizi gereklidir."
            ),
            "qc_title": "SİSMİK PİK & KALİTE KONTROL (QC) ÖZETİ",
            "picked": "İşaretlenen İz",
            "dead_muted": "Ölü / Kapatılan",
            "hil_edits": "HIL Manuel Düzeltme",
            "model_fit": "t-x Model Uyumu",
            "layers_title": "YERALTI HIZ-DERİNLİK KATMAN MODELİ",
            "col_layer": "Katman",
            "col_top": "Üst (m)",
            "col_bot": "Alt (m)",
            "col_thk": "Kalınlık (m)",
            "col_vel": "Hız (m/s)",
            "col_vs": "Vs (m/s)",
            "col_status": "Durum",
            "half_space": "Yarı-uzay",
            "measured_vs": "Ölçülmüş Vs",
            "empirical_vs": "Ampirik Vs",
            "vp_only": "Yalnızca Vp",
            "xai_title": "DETERMİNİSTİK XAI MÜHENDİSLİK GEREKÇESİ",
            "warn_title": "MÜHENDİSLİK UYARILARI VE 1B SINIR KOŞULLARI",
            "page2_title": "SİSMİK VE YERALTI GÖRSEL TANILAMA (300 DPI)",
            "fig_seis": "Şekil 1: İşlenmiş Sismogram ve Güven Kodlu İlk Varış Pikleri",
            "fig_vel": "Şekil 2: Zaman-Uzaklık (t-x) Ters Çözümü ve 2B Hız-Derinlik Kesiti",
            "shallow_extrap_warn": (
                "UYARI: Sığ profil (>5 m veya <=760 m/s yarı-uzay uzatması). Bu sonuç yalnızca "
                "ön değerlendirmedir; resmi TBDY 2018 uyumu için >=25 m MASW/sondaj ölçümü gerekir."
            ),
            "resolved_lbl": "Çözümlenen",
            "extrap_lbl": "30 m Uzatma",
            "status_lbl": "Durum",
            "extrap_yes": "Evet (+{m:.1f} m alt katman uzatma)",
            "extrap_no": "Hayır (tam 30 m çözümlendi)",
        }
    return {
        "banner_title": "STRATASCAN · SEISMIC REFRACTION & GEOTECHNICAL REPORT",
        "site": "Site ID",
        "dataset": "Dataset",
        "wave": "Wave Type",
        "date": "Generated",
        "tbdy_title": "TBDY 2018 LOCAL SOIL CLASSIFICATION (TABLE 16.1)",
        "p_guard_title": "P-WAVE (Vp) REFRACTION SUMMARY — TBDY 2018 Vs30 NOT APPLICABLE",
        "p_guard_body": (
            "This dataset contains P-wave (Vp) refraction velocities only. Per SPEC 5.1 "
            "geophysical integrity rules, Vp models are never silently mapped to Vs30 or "
            "code-compliant TBDY 2018 site classes. Measured SH-wave or MASW Vs data is required."
        ),
        "empirical_warn": (
            "WARNING: Vs values were empirically estimated from Vp (is_empirical_estimate=True). "
            "Preliminary screening only — NOT compliant for official TBDY 2018 structural design."
        ),
        "unverified_warn": (
            "CLIENT-SUPPLIED (UNVERIFIED MODEL): No server-verified layer model accompanied this "
            "report; Vs30 consistency with subsurface layers could not be audited server-side."
        ),
        "zf_warn": (
            "MANDATORY SITE-SPECIFIC STUDY (ZF): Per TBDY 2018 Section 16.4, dedicated "
            "geotechnical and dynamic site-response investigation is required."
        ),
        "qc_title": "SEISMIC PICKING & QUALITY CONTROL (QC) SUMMARY",
        "picked": "Picked Traces",
        "dead_muted": "Dead / Muted",
        "hil_edits": "HIL Overrides",
        "model_fit": "t-x Model Fit",
        "layers_title": "SUBSURFACE VELOCITY-DEPTH LAYER MODEL",
        "col_layer": "Layer",
        "col_top": "Top (m)",
        "col_bot": "Bottom (m)",
        "col_thk": "Thickness (m)",
        "col_vel": "Velocity (m/s)",
        "col_vs": "Vs (m/s)",
        "col_status": "Status",
        "half_space": "Half-space",
        "measured_vs": "Measured Vs",
        "empirical_vs": "Empirical Vs",
        "vp_only": "Vp Only",
        "xai_title": "DETERMINISTIC XAI ENGINEERING RATIONALE",
        "warn_title": "ENGINEERING WARNINGS & 1D MODELING ASSUMPTIONS",
        "page2_title": "SEISMIC & SUBSURFACE VISUAL DIAGNOSTICS (300 DPI)",
        "fig_seis": "Figure 1: Processed Seismogram with Confidence-Coded First-Break Picks",
        "fig_vel": "Figure 2: Traveltime (t-x) Inversion & 2D Subsurface Velocity-Depth Profile",
        "shallow_extrap_warn": (
            "WARNING: Shallow profile (>5 m or <=760 m/s half-space extrapolation). Preliminary "
            "screening only — NOT compliant for official TBDY 2018 structural design."
        ),
        "resolved_lbl": "Resolved",
        "extrap_lbl": "30 m Extrap",
        "status_lbl": "Status",
        "extrap_yes": "Yes (+{m:.1f} m constant bottom layer)",
        "extrap_no": "No (full 30 m resolved)",
    }


_PDF_COMPLIANCE_LABELS: dict[tuple[str, str], str] = {
    ("measured_vs_full_30m_compliant", "en"): "Code-Compliant (Measured Vs, Full 30 m)",
    ("measured_vs_full_30m_compliant", "tr"): "Yönetmeliğe Uygun (Ölçülmüş Vs, Tam 30 m)",
    ("measured_vs_with_minor_bedrock_extrapolation", "en"): (
        "Measured Vs (Minor <=5 m Bedrock Extrap > 760 m/s)"
    ),
    ("measured_vs_with_minor_bedrock_extrapolation", "tr"): (
        "Ölçülmüş Vs (<=5 m Ana Kaya > 760 m/s Uzatma)"
    ),
    ("preliminary_shallow_extrapolation_not_code_compliant", "en"): (
        "Preliminary Only — Shallow Extrap (Not Code-Compliant)"
    ),
    ("preliminary_shallow_extrapolation_not_code_compliant", "tr"): (
        "Yalnızca Ön Değerlendirme — Sığ Uzatma (Yönetmeliğe Uygun Değil)"
    ),
    ("preliminary_empirical_estimate_not_code_compliant", "en"): (
        "Preliminary Only — Empirical Vp->Vs (Not Code-Compliant)"
    ),
    ("preliminary_empirical_estimate_not_code_compliant", "tr"): (
        "Yalnızca Ön Değerlendirme — Ampirik Vp->Vs (Yönetmeliğe Uygun Değil)"
    ),
    ("requires_site_specific_study_zf", "en"): "Mandatory Site-Specific Study (ZF)",
    ("requires_site_specific_study_zf", "tr"): "Sahaya Özel Analiz Zorunlu (ZF)",
    ("requires_site_specific_study_zf_and_empirical_not_code_compliant", "en"): (
        "Mandatory Study (ZF) + Empirical Non-Compliant"
    ),
    ("requires_site_specific_study_zf_and_empirical_not_code_compliant", "tr"): (
        "Sahaya Özel Analiz Zorunlu (ZF) + Ampirik Ön Tahmin"
    ),
}


_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _png_dimensions_px(png_bytes: bytes) -> tuple[int, int] | None:
    """Parse `(width, height)` in pixels from a PNG IHDR header when present."""
    if len(png_bytes) < 24 or png_bytes[:8] != _PNG_MAGIC or png_bytes[12:16] != b"IHDR":
        return None
    px_w, px_h = struct.unpack(">II", png_bytes[16:24])
    if px_w == 0 or px_h == 0:
        return None
    return int(px_w), int(px_h)


def _scaled_png_dimensions_mm(
    png_bytes: bytes,
    *,
    max_w_mm: float = 186.0,
    max_h_mm: float = 115.0,
) -> tuple[float, float]:
    """Compute proportional `(width_mm, height_mm)` bounded inside `(max_w_mm, max_h_mm)`."""
    dims = _png_dimensions_px(png_bytes)
    if dims is None:
        return max_w_mm, min(max_h_mm, 105.0)
    px_w, px_h = dims
    aspect = px_h / px_w
    render_w = max_w_mm
    render_h = render_w * aspect
    if render_h > max_h_mm:
        render_h = max_h_mm
        render_w = render_h / aspect
    return render_w, render_h


def _count_wrapped_lines(pdf: FPDF, width: float, line_h: float, text: str) -> int:
    """Measure wrapped line count using fpdf2 dry-run layout."""
    lines = pdf.multi_cell(width, line_h, text, align="L", dry_run=True, output="LINES")
    return max(1, len(lines)) if isinstance(lines, (list, tuple)) else 1


def _safe_text(text: str) -> str:
    """Strip C0/DEL control chars and non-BMP glyphs outside DejaVuSans coverage."""
    cleaned = re.sub(r"[\x00-\x1f\x7f\U00010000-\U0010ffff]", " ", text)
    return " ".join(cleaned.split())


def _render_section_heading(pdf: _StrataScanPDF, title: str) -> None:
    pdf.ln(3.0)
    pdf.set_font("DejaVu", "B", 9.0)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0.0, 5.5, title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(203, 213, 225)
    pdf.line(12.0, pdf.get_y(), 198.0, pdf.get_y())
    pdf.ln(1.8)


def build_engineering_pdf_report(data: PDFReportInput) -> bytes:
    """Render a 1-2 page printable engineering PDF report and return raw PDF bytes."""
    lbl = _labels(data.lang)
    pdf = _StrataScanPDF(
        lang=data.lang,
        generated_at=data.generated_at_utc,
        audit_digest=data.audit_digest,
    )
    pdf.alias_nb_pages()
    pdf.add_page()

    # --- Top Technical Header Banner ---
    pdf.set_font("DejaVu", "", 8.0)
    meta_line = _safe_text(
        f"{lbl['site']}: {data.site_id}  |  {lbl['dataset']}: {data.source_name}  |  "
        f"{lbl['wave']}: {data.wave_type}  |  {lbl['date']}: {data.generated_at_utc}"
    )
    n_meta_lines = _count_wrapped_lines(pdf, 180.0, 4.4, meta_line)
    banner_h = max(18.0, 9.5 + n_meta_lines * 4.4)
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(12.0, 12.0, 186.0, banner_h, style="F")
    pdf.set_xy(15.0, 14.5)
    pdf.set_font("DejaVu", "B", 11.5)
    pdf.set_text_color(248, 250, 252)
    pdf.cell(180.0, 6.0, lbl["banner_title"], new_x="LMARGIN", new_y="NEXT")

    pdf.set_x(15.0)
    pdf.set_font("DejaVu", "", 8.0)
    pdf.set_text_color(203, 213, 225)
    pdf.multi_cell(180.0, 4.4, meta_line, align="L")
    pdf.set_y(12.0 + banner_h + 3.5)

    # --- TBDY 2018 Classification Box OR P-Wave Geophysical Integrity Guard ---
    if data.tbdy_report is not None:
        rep = data.tbdy_report
        cls = rep.classification
        soil_code = cls.soil_class.value
        r, g, b = _CLASS_RGB.get(soil_code, (30, 64, 175))

        desc = cls.description_tr if data.lang == "tr" else cls.description_en
        extra_borehole = ""
        if cls.n60_30 is not None:
            extra_borehole += f" · (N60)30={cls.n60_30:.1f}"
        if cls.cu_30_kpa is not None:
            extra_borehole += f" · (cu)30={cls.cu_30_kpa:.1f} kPa"
        desc_text = _safe_text(
            f"Vs30 = {rep.vs30_m_s:.1f} m/s{extra_borehole} · {cls.vs30_threshold_rule} · {desc}"
        )
        extrap_str = (
            lbl["extrap_yes"].format(m=rep.extrapolated_thickness_m)
            if rep.extrapolated_to_30m
            else lbl["extrap_no"]
        )
        readable_status = _PDF_COMPLIANCE_LABELS.get(
            (rep.code_compliance_status, data.lang), rep.code_compliance_status
        )
        status_text = _safe_text(
            f"{lbl['resolved_lbl']}: {rep.resolved_depth_m:.1f} m | "
            f"{lbl['extrap_lbl']}: {extrap_str} | "
            f"{lbl['status_lbl']}: {readable_status}"
        )

        # Dynamically size box height so long Turkish ZF/compliance lines never overflow
        pdf.set_font("DejaVu", "B", 8.2)
        n_desc_lines = _count_wrapped_lines(pdf, 151.0, 4.2, desc_text)
        pdf.set_font("DejaVu", "", 7.4)
        n_status_lines = _count_wrapped_lines(pdf, 151.0, 3.9, status_text)
        text_h = 4.2 + n_desc_lines * 4.2 + n_status_lines * 3.9
        box_h = max(29.0, text_h + 6.0)

        box_y = pdf.get_y()
        pdf.set_fill_color(248, 250, 252)
        pdf.set_draw_color(r, g, b)
        pdf.set_line_width(0.6)
        pdf.rect(12.0, box_y, 186.0, box_h, style="DF")

        # Colored soil class badge on left (vertically centered inside dynamic box)
        badge_y = box_y + max(3.5, 0.5 * (box_h - 22.0))
        pdf.set_fill_color(r, g, b)
        pdf.rect(14.5, badge_y, 26.0, 22.0, style="F")
        pdf.set_xy(14.5, badge_y + 6.0)
        pdf.set_font("DejaVu", "B", 16.0)
        pdf.set_text_color(255, 255, 255)
        pdf.cell(26.0, 10.0, soil_code, align="C")

        # Details on right (multi_cell guarantees clean wrapping inside box)
        pdf.set_xy(43.5, box_y + 2.5)
        pdf.set_font("DejaVu", "B", 8.2)
        pdf.set_text_color(r, g, b)
        pdf.cell(151.0, 4.2, lbl["tbdy_title"], new_x="LMARGIN", new_y="NEXT")

        pdf.set_x(43.5)
        pdf.set_font("DejaVu", "B", 8.2)
        pdf.set_text_color(15, 23, 42)
        pdf.multi_cell(151.0, 4.2, desc_text, align="L")

        pdf.set_x(43.5)
        pdf.set_font("DejaVu", "", 7.4)
        pdf.set_text_color(51, 65, 85)
        pdf.multi_cell(151.0, 3.9, status_text, align="L")

        pdf.set_y(max(box_y + box_h + 2.0, pdf.get_y() + 2.0))
        pdf.set_line_width(0.2)

        # Prominent warning banners for unverified client report, empirical, shallow, or ZF triggers
        if data.unverified_client_report:
            pdf.set_fill_color(254, 243, 199)
            pdf.set_draw_color(217, 119, 6)
            pdf.set_text_color(146, 64, 14)
            pdf.set_font("DejaVu", "B", 7.8)
            pdf.multi_cell(186.0, 4.3, lbl["unverified_warn"], border=1, fill=True)
            pdf.ln(1.5)
        if rep.is_empirical_vs_estimate or not rep.is_measured_vs:
            pdf.set_fill_color(254, 243, 199)
            pdf.set_draw_color(217, 119, 6)
            pdf.set_text_color(146, 64, 14)
            pdf.set_font("DejaVu", "B", 7.8)
            pdf.multi_cell(186.0, 4.3, lbl["empirical_warn"], border=1, fill=True)
            pdf.ln(1.5)
        bottom_vs = rep.layers[-1].vs_m_s if rep.layers else None
        is_shallow_extrap = rep.extrapolated_to_30m and (
            (30.0 - rep.resolved_depth_m) > 5.0 or (bottom_vs is not None and bottom_vs <= 760.0)
        )
        if (
            rep.code_compliance_status == "preliminary_shallow_extrapolation_not_code_compliant"
            or (is_shallow_extrap and rep.is_measured_vs and not rep.is_empirical_vs_estimate)
        ):
            pdf.set_fill_color(254, 243, 199)
            pdf.set_draw_color(217, 119, 6)
            pdf.set_text_color(146, 64, 14)
            pdf.set_font("DejaVu", "B", 7.8)
            pdf.multi_cell(186.0, 4.3, lbl["shallow_extrap_warn"], border=1, fill=True)
            pdf.ln(1.5)
        if cls.requires_site_specific_study:
            pdf.set_fill_color(254, 226, 226)
            pdf.set_draw_color(220, 38, 38)
            pdf.set_text_color(153, 27, 27)
            pdf.set_font("DejaVu", "B", 7.8)
            pdf.multi_cell(186.0, 4.3, lbl["zf_warn"], border=1, fill=True)
            pdf.ln(1.5)
    else:
        pdf.set_fill_color(241, 245, 249)
        pdf.set_draw_color(100, 116, 139)
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("DejaVu", "B", 8.5)
        pdf.cell(
            186.0,
            5.5,
            f"  {lbl['p_guard_title']}",
            border="LTR",
            fill=True,
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.set_font("DejaVu", "", 7.8)
        pdf.set_text_color(51, 65, 85)
        pdf.multi_cell(186.0, 4.2, f"  {lbl['p_guard_body']}", border="LBR", fill=True)
        pdf.ln(1.5)

    # --- Picking & QC Strip ---
    _render_section_heading(pdf, lbl["qc_title"])
    fit_str = (
        f"{data.rmse_ms:.2f} ms · R²={data.r_squared:.3f}"
        if (data.rmse_ms is not None and data.r_squared is not None)
        else "—"
    )
    dead_str = f"{len(data.dead_channels)} / {len(data.muted_channels)}"
    kpi_items = [
        (lbl["picked"], f"{data.n_picked} / {data.n_traces}"),
        (lbl["dead_muted"], dead_str),
        (lbl["hil_edits"], str(data.manual_overrides_count)),
        (lbl["model_fit"], fit_str),
    ]
    col_w = 186.0 / 4.0
    kpi_y = pdf.get_y()
    for idx, (k_lbl, k_val) in enumerate(kpi_items):
        x0 = 12.0 + idx * col_w
        pdf.set_fill_color(248, 250, 252)
        pdf.set_draw_color(226, 232, 240)
        pdf.rect(x0, kpi_y, col_w - 1.5, 12.5, style="DF")
        pdf.set_xy(x0 + 2.0, kpi_y + 1.5)
        pdf.set_font("DejaVu", "", 7.2)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(col_w - 5.0, 3.8, k_lbl)
        pdf.set_xy(x0 + 2.0, kpi_y + 5.8)
        pdf.set_text_color(15, 23, 42)
        val_txt = _safe_text(k_val)
        max_w = col_w - 5.0
        font_pt = 8.2
        pdf.set_font("DejaVu", "B", font_pt)
        while pdf.get_string_width(val_txt) > max_w and font_pt > 6.2:
            font_pt -= 0.4
            pdf.set_font("DejaVu", "B", font_pt)
        if pdf.get_string_width(val_txt) > max_w:
            while len(val_txt) > 3 and pdf.get_string_width(val_txt + "...") > max_w:
                val_txt = val_txt[:-1]
            val_txt = val_txt + "..."
        pdf.cell(max_w, 4.8, val_txt)
    pdf.set_y(kpi_y + 14.5)

    # --- Velocity-Depth Layer Table ---
    if data.layers:
        _render_section_heading(pdf, lbl["layers_title"])
        headers = [
            (lbl["col_layer"], 18.0, "C"),
            (lbl["col_top"], 24.0, "R"),
            (lbl["col_bot"], 28.0, "R"),
            (lbl["col_thk"], 28.0, "R"),
            (lbl["col_vel"], 30.0, "R"),
            (lbl["col_vs"], 26.0, "R"),
            (lbl["col_status"], 32.0, "C"),
        ]
        pdf.set_fill_color(30, 41, 59)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("DejaVu", "B", 7.8)
        for h_txt, w_mm, align in headers:
            pdf.cell(w_mm, 6.2, h_txt, border=1, align=align, fill=True)
        pdf.ln()

        pdf.set_font("DejaVu", "", 7.8)
        pdf.set_text_color(15, 23, 42)
        for row_i, ly in enumerate(data.layers):
            fill = row_i % 2 == 1
            pdf.set_fill_color(248, 250, 252)
            bot_s = (
                f"{ly.bottom_depth_m:.2f}" if ly.bottom_depth_m is not None else lbl["half_space"]
            )
            thk_s = f"{ly.thickness_m:.2f}" if ly.thickness_m is not None else "—"
            vs_s = f"{ly.vs_m_s:.1f}" if ly.vs_m_s is not None else "—"
            if ly.is_measured_vs:
                st_s = lbl["measured_vs"]
            elif ly.is_empirical_estimate:
                st_s = lbl["empirical_vs"]
            else:
                st_s = lbl["vp_only"]

            row_vals = [
                (str(ly.layer_index), 18.0, "C"),
                (f"{ly.top_depth_m:.2f}", 24.0, "R"),
                (bot_s, 28.0, "R"),
                (thk_s, 28.0, "R"),
                (f"{ly.velocity_m_s:.1f}", 30.0, "R"),
                (vs_s, 26.0, "R"),
                (st_s, 32.0, "C"),
            ]
            for val, w_mm, align in row_vals:
                pdf.cell(w_mm, 5.8, val, border=1, align=align, fill=fill)
            pdf.ln()

    # --- Deterministic XAI Rationale ---
    if data.xai_summary.strip():
        _render_section_heading(pdf, lbl["xai_title"])
        pdf.set_fill_color(248, 250, 252)
        pdf.set_draw_color(203, 213, 225)
        pdf.set_font("DejaVu", "", 8.0)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(186.0, 4.4, _safe_text(data.xai_summary), border=1, fill=True, align="L")

    # --- Engineering Warnings & 1D Modeling Assumptions ---
    all_warnings: list[str] = list(data.warnings)
    if data.tbdy_report is not None:
        for w in data.tbdy_report.warnings:
            if w not in all_warnings:
                all_warnings.append(w)

    if all_warnings:
        _render_section_heading(pdf, lbl["warn_title"])
        pdf.set_font("DejaVu", "", 7.6)
        pdf.set_text_color(71, 85, 105)
        for warning in all_warnings:
            pdf.multi_cell(186.0, 4.0, f"• {_safe_text(warning)}", align="L")
            pdf.ln(0.5)

    # --- Page 2: Embedded High-Resolution Figures (300 DPI) ---
    if data.seismogram_png is not None or data.velocity_png is not None:
        pdf.add_page()
        pdf.set_fill_color(15, 23, 42)
        pdf.rect(12.0, 12.0, 186.0, 11.0, style="F")
        pdf.set_xy(15.0, 14.5)
        pdf.set_font("DejaVu", "B", 10.0)
        pdf.set_text_color(248, 250, 252)
        pdf.cell(180.0, 6.0, lbl["page2_title"], new_x="LMARGIN", new_y="NEXT")
        pdf.set_y(26.5)

        if data.seismogram_png is not None:
            pdf.set_font("DejaVu", "B", 8.5)
            pdf.set_text_color(15, 23, 42)
            pdf.cell(0.0, 5.0, lbl["fig_seis"], new_x="LMARGIN", new_y="NEXT")
            render_w, render_h = _scaled_png_dimensions_mm(
                data.seismogram_png, max_w_mm=186.0, max_h_mm=115.0
            )
            img_x = 12.0 + 0.5 * (186.0 - render_w)
            img_y = pdf.get_y() + 1.0
            pdf.image(
                io.BytesIO(data.seismogram_png),
                x=img_x,
                y=img_y,
                w=render_w,
                h=render_h,
            )
            pdf.set_y(img_y + render_h + 6.0)

        if data.velocity_png is not None:
            render_w, render_h = _scaled_png_dimensions_mm(
                data.velocity_png, max_w_mm=186.0, max_h_mm=115.0
            )
            remaining_h = pdf.h - pdf.b_margin - pdf.get_y()
            if remaining_h < render_h + 15.0:
                pdf.add_page()
                pdf.set_y(16.0)
            pdf.set_font("DejaVu", "B", 8.5)
            pdf.set_text_color(15, 23, 42)
            pdf.cell(0.0, 5.0, lbl["fig_vel"], new_x="LMARGIN", new_y="NEXT")
            img_x = 12.0 + 0.5 * (186.0 - render_w)
            img_y = pdf.get_y() + 1.0
            pdf.image(
                io.BytesIO(data.velocity_png),
                x=img_x,
                y=img_y,
                w=render_w,
                h=render_h,
            )
            pdf.set_y(img_y + render_h + 4.0)

    out: Any = pdf.output()
    return bytes(out)
