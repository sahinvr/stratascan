"""Pure HTML/flexbox visual components, boundary gauge, XAI summaries, HIL delta, and CSV export.

Kept free of Streamlit runtime imports and fragile internal CSS class hacks so every
component is deterministic, portable across Streamlit versions, and directly unit-testable.
"""

from __future__ import annotations

import csv
import html
import io
import statistics
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from stratascan.ui.i18n import Language, t

_K = TypeVar("_K")
_V = TypeVar("_V")


class BoundedLRUCache(Generic[_K, _V]):
    """Fixed-capacity LRU cache preventing unbounded session memory growth."""

    def __init__(self, max_entries: int = 8) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1.")
        self.max_entries = max_entries
        self._store: OrderedDict[_K, _V] = OrderedDict()

    def get(self, key: _K) -> _V | None:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def set(self, key: _K, value: _V) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = value
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def __contains__(self, key: object) -> bool:
        return key in self._store

    def __len__(self) -> int:
        return len(self._store)

TBDY_BADGE_COLORS: dict[str, tuple[str, str]] = {
    "ZA": ("#15803d", "#dcfce7"),
    "ZB": ("#166534", "#dcfce7"),
    "ZC": ("#1d4ed8", "#dbeafe"),
    "ZD": ("#b45309", "#fef3c7"),
    "ZE": ("#b91c1c", "#fee2e2"),
    "ZF": ("#991b1b", "#fee2e2"),
}


@dataclass(frozen=True)
class BoundaryProximity:
    """Piecewise gauge position (0-100%) and distance to nearest TBDY 2018 Vs30 boundary."""

    vs30_m_s: float
    position_pct: float
    nearest_boundary_m_s: float
    distance_m_s: float
    adjacent_class: str
    direction: str  # "above" or "below"


@dataclass(frozen=True)
class HILDeltaSummary:
    """Comparison metrics between automatic baseline and current Human-in-the-Loop state."""

    has_edits: bool
    n_overrides: int
    n_muted: int
    baseline_rmse_ms: float | None
    current_rmse_ms: float | None
    baseline_vs30_m_s: float | None
    current_vs30_m_s: float | None
    baseline_soil_class: str | None
    current_soil_class: str | None


def build_command_header_html(
    *,
    source_name: str,
    n_traces: int,
    wave_type: str,
    api_online: bool,
    model_loaded: bool,
    lang: Language = "en",
) -> str:
    """Render a compact 1-row technical workstation command header."""
    wave_label = t("wave_sh", lang) if wave_type == "SH" else t("wave_p", lang)
    if api_online and model_loaded:
        dot_color = "#16a34a"
        status_text = t("api_ready", lang)
    elif api_online:
        dot_color = "#eab308"
        status_text = t("api_no_model", lang)
    else:
        dot_color = "#dc2626"
        status_text = t("api_offline", lang)

    safe_source = html.escape(source_name)
    return (
        "<div style='display:flex;align-items:center;justify-content:space-between;"
        "flex-wrap:wrap;gap:10px;padding:10px 14px;background:#ffffff;"
        "border:1px solid #cbd5e1;border-radius:8px;margin-bottom:8px;'>"
        "<div style='display:flex;align-items:center;gap:10px;flex-wrap:wrap;'>"
        "<span style='background:#0f766e;color:#ffffff;font-weight:700;font-size:13px;"
        "padding:3px 9px;border-radius:5px;letter-spacing:0.4px;'>STRATASCAN</span>"
        f"<span style='font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
        f"font-size:13px;color:#0f172a;font-weight:600;'>{safe_source}</span>"
        f"<span style='font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
        f"font-size:12px;color:#475569;background:#f1f5f9;padding:2px 8px;border-radius:4px;'>"
        f"{n_traces} ch · {html.escape(wave_label)}</span>"
        "</div>"
        "<div style='display:flex;align-items:center;gap:8px;font-size:12px;color:#334155;'>"
        f"<span style='display:inline-block;width:9px;height:9px;border-radius:50%;"
        f"background:{dot_color};'></span>"
        f"<span style='font-weight:600;'>{html.escape(status_text)}</span>"
        "</div>"
        "</div>"
    )


def build_channel_qc_ribbon_html(
    picks: list[dict[str, Any]],
    *,
    selected_trace: int | None = None,
    lang: Language = "en",
) -> str:
    """Render a compact horizontal Channel QC health ribbon (1 block per channel)."""
    blocks: list[str] = []
    for item in picks:
        idx = int(item["trace_index"])
        is_muted = bool(item.get("is_muted", False))
        is_override = bool(item.get("is_manual_override", False))
        reason = item.get("flagged_reason")
        level = str(item.get("confidence_level", "low"))
        pick_ms = item.get("final_pick_ms")
        offset = item.get("offset_m")
        snr = item.get("local_snr_db")

        if is_muted or reason in ("dead_channel", "corrupted_channel", "manual_muted"):
            bg = "#64748b"
            symbol = "×"
            status_lbl = str(reason or "dead")
        elif is_override:
            bg = "#9333ea"
            symbol = "★"
            status_lbl = "manual_override"
        elif level == "high":
            bg = "#16a34a"
            symbol = str(idx + 1)
            status_lbl = "high"
        elif level == "medium":
            bg = "#eab308"
            symbol = str(idx + 1)
            status_lbl = str(reason or "medium")
        else:
            bg = "#dc2626"
            symbol = str(idx + 1)
            status_lbl = str(reason or "low")

        pick_str = f"{float(pick_ms):.1f} ms" if pick_ms is not None else "N/A"
        off_str = f"{float(offset):.1f} m" if offset is not None else "-"
        snr_str = f"{float(snr):.1f} dB" if snr is not None else "-"
        tooltip = html.escape(
            f"Ch {idx + 1} (idx {idx}) | {off_str} | Pick: {pick_str} | "
            f"SNR: {snr_str} | {status_lbl}"
        )
        ring = "outline:2px solid #0f172a;outline-offset:1px;" if selected_trace == idx else ""
        blocks.append(
            f"<div title='{tooltip}' style='flex:1 1 26px;min-width:24px;height:26px;"
            f"background:{bg};color:#ffffff;border-radius:4px;display:flex;align-items:center;"
            f"justify-content:center;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
            f"font-size:11px;font-weight:700;cursor:default;{ring}'>{symbol}</div>"
        )

    legend = (
        "■ High · ■ Medium · ■ Low · × Dead/Muted · ★ Override"
        if lang == "en"
        else "■ Yüksek · ■ Orta · ■ Düşük · × Ölü/Muted · ★ Manuel"
    )
    return (
        "<div style='background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;"
        "padding:8px 12px;margin-bottom:8px;'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;"
        "flex-wrap:wrap;margin-bottom:6px;font-size:11px;color:#475569;'>"
        f"<span style='font-weight:600;color:#0f172a;'>"
        f"{html.escape(t('qc_ribbon_title', lang))}</span>"
        f"<span>{html.escape(legend)}</span>"
        "</div>"
        f"<div style='display:flex;gap:4px;flex-wrap:wrap;'>{''.join(blocks)}</div>"
        "</div>"
    )


def compute_boundary_proximity(vs30_m_s: float) -> BoundaryProximity:
    """Map `Vs30` onto 5 equal visual bands (ZE|ZD|ZC|ZB|ZA) and compute nearest threshold gap."""
    if vs30_m_s <= 0.0:
        raise ValueError("vs30_m_s must be strictly positive.")

    # Piecewise linear mapping across 5 equal 20% visual bands:
    # [0, 180) -> 0..20%, [180, 360] -> 20..40%, (360, 760] -> 40..60%,
    # (760, 1500] -> 60..80%, (1500, 2250+] -> 80..100%
    if vs30_m_s < 180.0:
        pos = 20.0 * (vs30_m_s / 180.0)
        return BoundaryProximity(vs30_m_s, pos, 180.0, 180.0 - vs30_m_s, "ZD", "below")

    if vs30_m_s <= 360.0:
        pos = 20.0 + 20.0 * ((vs30_m_s - 180.0) / 180.0)
        d_low = vs30_m_s - 180.0
        d_high = 360.0 - vs30_m_s
        if d_low <= d_high:
            return BoundaryProximity(vs30_m_s, pos, 180.0, d_low, "ZE", "above")
        return BoundaryProximity(vs30_m_s, pos, 360.0, d_high, "ZC", "below")

    if vs30_m_s <= 760.0:
        pos = 40.0 + 20.0 * ((vs30_m_s - 360.0) / 400.0)
        d_low = vs30_m_s - 360.0
        d_high = 760.0 - vs30_m_s
        if d_low <= d_high:
            return BoundaryProximity(vs30_m_s, pos, 360.0, d_low, "ZD", "above")
        return BoundaryProximity(vs30_m_s, pos, 760.0, d_high, "ZB", "below")

    if vs30_m_s <= 1500.0:
        pos = 60.0 + 20.0 * ((vs30_m_s - 760.0) / 740.0)
        d_low = vs30_m_s - 760.0
        d_high = 1500.0 - vs30_m_s
        if d_low <= d_high:
            return BoundaryProximity(vs30_m_s, pos, 760.0, d_low, "ZC", "above")
        return BoundaryProximity(vs30_m_s, pos, 1500.0, d_high, "ZA", "below")

    pos = min(80.0 + 20.0 * ((vs30_m_s - 1500.0) / 750.0), 99.0)
    return BoundaryProximity(vs30_m_s, pos, 1500.0, vs30_m_s - 1500.0, "ZB", "above")


def build_tbdy_gauge_html(
    vs30_m_s: float,
    soil_class: str,
    *,
    lang: Language = "en",
) -> str:
    """Render a piecewise TBDY 2018 Vs30 threshold scale with marker needle and boundary gap."""
    prox = compute_boundary_proximity(vs30_m_s)
    if lang == "tr":
        gap_text = (
            f"{prox.adjacent_class} sınırına ({prox.nearest_boundary_m_s:.0f} m/s) "
            f"{prox.distance_m_s:.1f} m/s kaldı"
        )
        zf_note = (
            " · ZF özel zemin kuralı aktif (sahaya özel araştırma gerekir)"
            if soil_class == "ZF"
            else ""
        )
    else:
        gap_text = (
            f"{prox.distance_m_s:.1f} m/s to {prox.adjacent_class} boundary "
            f"({prox.nearest_boundary_m_s:.0f} m/s)"
        )
        zf_note = (
            " · ZF special-site override active (site-specific study required)"
            if soil_class == "ZF"
            else ""
        )

    bands = (
        ("ZE", "<180", "#dc2626"),
        ("ZD", "180–360", "#d97706"),
        ("ZC", "360–760", "#2563eb"),
        ("ZB", "760–1500", "#16a34a"),
        ("ZA", ">1500", "#15803d"),
    )
    band_html = "".join(
        f"<div style='flex:1;background:{color};color:#ffffff;padding:6px 4px;text-align:center;"
        f"font-size:11px;font-weight:700;border-right:1px solid #ffffff;'>"
        f"{cls}<div style='font-size:10px;font-weight:400;opacity:0.92;'>{rng}</div></div>"
        for cls, rng, color in bands
    )

    needle_left = f"{prox.position_pct:.1f}%"
    return (
        "<div style='background:#ffffff;border:1px solid #cbd5e1;border-radius:8px;"
        "padding:12px 14px;margin-bottom:10px;'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;"
        "flex-wrap:wrap;margin-bottom:10px;'>"
        f"<span style='font-size:13px;font-weight:700;color:#0f172a;'>"
        f"{html.escape(t('tbdy_gauge_title', lang))}</span>"
        f"<span style='font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
        f"font-size:12px;color:#334155;font-weight:600;'>"
        f"Vs30 = {vs30_m_s:.1f} m/s · {html.escape(gap_text + zf_note)}</span>"
        "</div>"
        "<div style='position:relative;padding-top:16px;'>"
        f"<div style='position:absolute;top:0;left:{needle_left};transform:translateX(-50%);"
        "font-size:12px;font-weight:800;color:#0f172a;'>▼</div>"
        f"<div style='display:flex;border-radius:6px;overflow:hidden;'>{band_html}</div>"
        f"<div style='position:absolute;top:14px;bottom:0;left:{needle_left};"
        "width:3px;background:#0f172a;transform:translateX(-50%);'></div>"
        "</div>"
        "</div>"
    )


_COMPLIANCE_LABELS: dict[tuple[str, str], str] = {
    ("measured_vs_full_30m_compliant", "en"): "Code-Compliant (Measured Vs, Full 30 m)",
    ("measured_vs_full_30m_compliant", "tr"): "Yönetmeliğe Uygun (Ölçülmüş Vs, Tam 30 m)",
    ("measured_vs_with_minor_bedrock_extrapolation", "en"): (
        "Measured Vs (Minor <=5 m Bedrock Extrapolation > 760 m/s)"
    ),
    ("measured_vs_with_minor_bedrock_extrapolation", "tr"): (
        "Ölçülmüş Vs (Ana Kaya > 760 m/s Üzerinde <=5 m Sınırlı Uzatma)"
    ),
    ("preliminary_shallow_extrapolation_not_code_compliant", "en"): (
        "Preliminary Only — Shallow Profile (>5 m or <=760 m/s Extrapolation, Not Code-Compliant)"
    ),
    ("preliminary_shallow_extrapolation_not_code_compliant", "tr"): (
        "Yalnızca Ön Değerlendirme — Sığ Profil (>5 m veya <=760 m/s, Yönetmeliğe Uygun Değil)"
    ),
    ("preliminary_empirical_estimate_not_code_compliant", "en"): (
        "Preliminary Only — Empirical Vp->Vs Estimate (Not Code-Compliant)"
    ),
    ("preliminary_empirical_estimate_not_code_compliant", "tr"): (
        "Yalnızca Ön Değerlendirme — Ampirik Vp->Vs Tahmini (Yönetmeliğe Uygun Değil)"
    ),
    ("requires_site_specific_study_zf", "en"): (
        "Mandatory Site-Specific Study Required (ZF Triggers Present)"
    ),
    ("requires_site_specific_study_zf", "tr"): (
        "Sahaya Özel Zemin Davranış Analizi Zorunlu (ZF Tetikleyicileri)"
    ),
    ("requires_site_specific_study_zf_and_empirical_not_code_compliant", "en"): (
        "Mandatory Site-Specific Study (ZF) & Empirical Non-Code-Compliant Estimate"
    ),
    ("requires_site_specific_study_zf_and_empirical_not_code_compliant", "tr"): (
        "Sahaya Özel Araştırma Zorunlu (ZF) & Yönetmeliğe Uygun Olmayan Ampirik Tahmin"
    ),
}


def format_compliance_status(status: str, lang: Language = "en") -> str:
    """Translate internal `code_compliance_status` codes into clear EN/TR labels."""
    return _COMPLIANCE_LABELS.get((status, lang), status)


def build_tbdy_badge_html(
    soil_class: str,
    vs30_m_s: float,
    *,
    description: str,
    compliance_status: str,
    requires_site_study: bool,
    lang: Language = "en",
) -> str:
    """Render a color-coded TBDY 2018 soil class badge card."""
    fg, bg = TBDY_BADGE_COLORS.get(soil_class, ("#334155", "#f1f5f9"))
    study_tag = ""
    if requires_site_study:
        study_tag = (
            " · SAHAYA ÖZEL ANALİZ ZORUNLU"
            if lang == "tr"
            else " · SITE-SPECIFIC STUDY REQUIRED"
        )
    readable_status = format_compliance_status(compliance_status, lang=lang)
    return (
        f"<div style='background:{bg};border-left:5px solid {fg};border-radius:8px;"
        "padding:12px 14px;margin-bottom:10px;'>"
        "<div style='display:flex;align-items:baseline;justify-content:space-between;"
        "flex-wrap:wrap;'>"
        f"<span style='font-size:24px;font-weight:800;color:{fg};letter-spacing:0.5px;'>"
        f"TBDY 2018: {html.escape(soil_class)}</span>"
        f"<span style='font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
        f"font-size:16px;font-weight:700;color:#0f172a;'>Vs30 = {vs30_m_s:.1f} m/s</span>"
        "</div>"
        f"<div style='font-size:13px;color:#1e293b;margin-top:4px;'>"
        f"{html.escape(description)}</div>"
        f"<div style='font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;"
        f"color:{fg};margin-top:6px;font-weight:600;'>"
        f"{html.escape(readable_status + study_tag)}</div>"
        "</div>"
    )


def build_xai_picking_summary(
    pick_response: dict[str, Any],
    *,
    notch_enabled: bool = True,
    notch_freq_hz: float | None = 50.0,
    lang: Language = "en",
) -> str:
    """Generate a deterministic 2-3 sentence engineering rationale for picking QC & decisions."""
    picks = pick_response.get("picks", [])
    dead = pick_response.get("dead_trace_indices", [])
    corrupted = pick_response.get("corrupted_trace_indices", [])
    muted = pick_response.get("muted_trace_indices", [])
    corrected = [
        int(p["trace_index"]) + 1
        for p in picks
        if p.get("flagged_reason") == "physics_outlier_corrected"
    ]
    overrides = [int(p["trace_index"]) + 1 for p in picks if p.get("is_manual_override")]
    high_cnt = sum(
        1
        for p in picks
        if p.get("confidence_level") == "high" and p.get("final_pick_ms") is not None
    )
    picked_cnt = sum(1 for p in picks if p.get("final_pick_ms") is not None)
    total = int(pick_response.get("n_traces", len(picks)))
    notch_active = notch_enabled and notch_freq_hz is not None
    freq_label = f"{int(round(notch_freq_hz))} Hz" if notch_freq_hz is not None else "50/60 Hz"

    ml_aic_diffs = [
        abs(float(p["ml_ms"]) - float(p["aic_ms"]))
        for p in picks
        if p.get("ml_ms") is not None
        and p.get("aic_ms") is not None
        and p.get("final_pick_ms") is not None
    ]
    med_ml_aic_diff = float(statistics.median(ml_aic_diffs)) if len(ml_aic_diffs) >= 3 else 0.0

    parts: list[str] = []
    if lang == "tr":
        parts.append(
            f"{picked_cnt}/{total} kanalda ilk varış seçildi ({high_cnt} yüksek güvenli)."
        )
        if dead or corrupted or muted:
            dead_1 = [i + 1 for i in dead]
            corr_1 = [i + 1 for i in corrupted]
            muted_1 = [i + 1 for i in muted]
            parts.append(
                f"Dışlanan kanallar — ölü: {dead_1 or 'yok'}, bozuk: {corr_1 or 'yok'}, "
                f"manuel mute: {muted_1 or 'yok'}."
            )
        if corrected:
            parts.append(
                f"Kanal {corrected} düşük SNR / uzamsal sapma nedeniyle fizik hız-konisi "
                "filtresiyle düzeltildi."
            )
        if overrides:
            parts.append(f"Kanal {overrides} kullanıcı (HIL) düzeltmesiyle güncellendi.")
        if med_ml_aic_diff > 4.0:
            parts.append(
                f"Uyarı: ML ile klasik AIC arasındaki medyan fark yüksek "
                f"({med_ml_aic_diff:.1f} ms > 4.0 ms; olası saha dalgacık farkı) — "
                "temiz saha kayıtları için 'Yalnızca AIC + Fizik' (aic_physics) modu önerilir."
            )
        parts.append(
            f"{freq_label} Butler–Russell harmonik notch filtresi aktif."
            if notch_active
            else "Şebeke notch filtresi kapalı."
        )
    else:
        parts.append(
            f"Picked {picked_cnt}/{total} channels ({high_cnt} high-confidence consensus picks)."
        )
        if dead or corrupted or muted:
            dead_1 = [i + 1 for i in dead]
            corr_1 = [i + 1 for i in corrupted]
            muted_1 = [i + 1 for i in muted]
            parts.append(
                f"Excluded channels — dead: {dead_1 or 'none'}, corrupted: {corr_1 or 'none'}, "
                f"manual mute: {muted_1 or 'none'}."
            )
        if corrected:
            parts.append(
                f"Channels {corrected} were repaired via physics velocity-cone & monotonicity "
                "filtering."
            )
        if overrides:
            parts.append(f"Channels {overrides} reflect active Human-in-the-Loop overrides.")
        if med_ml_aic_diff > 4.0:
            parts.append(
                f"Advisory: Elevated ML-vs-AIC median discrepancy "
                f"({med_ml_aic_diff:.1f} ms > 4.0 ms; possible field wavelet domain gap) — "
                "consider switching Picker Engine to 'AIC + Physics Only' (aic_physics)."
            )
        parts.append(
            f"{freq_label} Butler-Russell harmonic notch filtering is active."
            if notch_active
            else "Mains notch filtering is disabled."
        )

    return " ".join(parts)


def build_xai_tbdy_summary(
    report_dict: dict[str, Any],
    *,
    lang: Language = "en",
) -> str:
    """Generate a deterministic 2-3 sentence engineering rationale for TBDY 2018 classification."""
    cls = report_dict["classification"]
    soil_class = str(cls["soil_class"])
    vs30 = float(report_dict["vs30_m_s"])
    resolved_depth = float(report_dict["resolved_depth_m"])
    extrap = bool(report_dict["extrapolated_to_30m"])
    is_emp = bool(report_dict.get("is_empirical_vs_estimate", False))
    is_meas = bool(report_dict.get("is_measured_vs", not is_emp))
    compliance = str(report_dict.get("code_compliance_status", ""))
    is_shallow_noncomp = compliance == "preliminary_shallow_extrapolation_not_code_compliant"
    zf_triggers = cls.get("zf_triggers", [])
    prox = compute_boundary_proximity(vs30)

    parts: list[str] = []
    if lang == "tr":
        depth_note = (
            f"Profil derinliği {resolved_depth:.1f} m (<30 m) olduğu için alt katman hızı "
            "30 m'ye sabit uzatıldı"
            if extrap
            else (
                f"Üst 30 m harmonik ortalaması ekstrapolasyonsuz hesaplandı "
                f"({resolved_depth:.1f} m)"
            )
        )
        parts.append(f"{depth_note} -> Vs30 = {vs30:.1f} m/s.")
        if soil_class == "ZF":
            parts.append(
                f"Özel zemin tetikleyicisi nedeniyle Tablo 16.1 gereği ZF atandı "
                f"({len(zf_triggers)} kriter); sahaya özel geoteknik araştırma zorunludur."
            )
        else:
            parts.append(
                f"TBDY 2018 Tablo 16.1 gereği {soil_class} sınıfı belirlendi "
                f"({prox.adjacent_class} sınırına {prox.distance_m_s:.1f} m/s mesafe)."
            )
        if is_emp or not is_meas:
            parts.append(
                "Uyarı: Vs değerleri P-dalgasından ampirik kestirimdir; resmi yönetmelik "
                "onayı için doğrudan SH veya MASW ölçümü gerekir."
            )
        elif is_shallow_noncomp:
            parts.append(
                "Uyarı: Çözümlenen derinlik veya >5 m uzatma / <=760 m/s alt tabaka nedeniyle "
                "sonuç yalnızca ön değerlendirmedir; resmi TBDY 2018 uyumu için 25–30 m "
                "derinliğe ulaşan MASW veya sondaj ölçümü gerekir."
            )
    else:
        depth_note = (
            f"Resolved depth ({resolved_depth:.1f} m < 30 m) required constant bottom-layer "
            "extrapolation to 30 m"
            if extrap
            else (
                f"30 m harmonic mean computed without extrapolation "
                f"(resolved depth {resolved_depth:.1f} m)"
            )
        )
        parts.append(f"{depth_note} -> Vs30 = {vs30:.1f} m/s.")
        if soil_class == "ZF":
            parts.append(
                f"Classified as ZF under TBDY 2018 Table 16.1 ({len(zf_triggers)} trigger(s)); "
                "site-specific dynamic response study is mandatory."
            )
        else:
            parts.append(
                f"Deterministic TBDY 2018 Table 16.1 class is {soil_class} "
                f"({prox.distance_m_s:.1f} m/s from {prox.adjacent_class} threshold)."
            )
        if is_emp or not is_meas:
            parts.append(
                "Warning: Vs values are empirical Vp-derived estimates and not code-compliant "
                "without direct SH or MASW confirmation."
            )
        elif is_shallow_noncomp:
            parts.append(
                "Warning: >5 m shallow extrapolation or <=760 m/s half-space; preliminary "
                "estimate only and NOT code-compliant without deeper >=25 m MASW/borehole Vs."
            )

    return " ".join(parts)


def build_xai_card_html(title: str, body_text: str) -> str:
    """Wrap deterministic XAI rationale text in a clean technical card."""
    return (
        "<div style='background:#f0fdfa;border:1px solid #99f6e4;border-left:4px solid #0f766e;"
        "border-radius:8px;padding:10px 14px;margin:8px 0;'>"
        f"<div style='font-size:12px;font-weight:700;color:#0f766e;margin-bottom:4px;'>"
        f"{html.escape(title)}</div>"
        f"<div style='font-size:13px;color:#0f172a;line-height:1.45;'>"
        f"{html.escape(body_text)}</div>"
        "</div>"
    )


def compute_hil_delta(
    *,
    n_overrides: int,
    n_muted: int,
    baseline_model: dict[str, Any] | None,
    current_model: dict[str, Any] | None,
    baseline_report: dict[str, Any] | None = None,
    current_report: dict[str, Any] | None = None,
) -> HILDeltaSummary:
    """Compute Before -> After Human-in-the-Loop delta metrics."""
    b_rmse = float(baseline_model["rmse_ms"]) if baseline_model else None
    c_rmse = float(current_model["rmse_ms"]) if current_model else None

    b_vs30 = (
        float(baseline_model["vs30"]["vs30_m_s"])
        if baseline_model and baseline_model.get("vs30")
        else None
    )
    c_vs30 = (
        float(current_model["vs30"]["vs30_m_s"])
        if current_model and current_model.get("vs30")
        else None
    )

    b_cls = (
        str(baseline_report["report"]["classification"]["soil_class"])
        if baseline_report
        else None
    )
    c_cls = (
        str(current_report["report"]["classification"]["soil_class"])
        if current_report
        else None
    )

    return HILDeltaSummary(
        has_edits=(n_overrides > 0 or n_muted > 0),
        n_overrides=n_overrides,
        n_muted=n_muted,
        baseline_rmse_ms=b_rmse,
        current_rmse_ms=c_rmse,
        baseline_vs30_m_s=b_vs30,
        current_vs30_m_s=c_vs30,
        baseline_soil_class=b_cls,
        current_soil_class=c_cls,
    )


def build_hil_delta_html(delta: HILDeltaSummary, *, lang: Language = "en") -> str:
    """Render compact Before -> After HIL delta banner."""
    if not delta.has_edits:
        return (
            "<div style='background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;"
            "padding:7px 12px;font-size:12px;color:#475569;margin-bottom:8px;'>"
            f"{html.escape(t('no_hil_edits', lang))}</div>"
        )

    chips: list[str] = [
        f"Overrides: {delta.n_overrides} · Muted: {delta.n_muted}"
        if lang == "en"
        else f"Düzeltme: {delta.n_overrides} · Mute: {delta.n_muted}"
    ]
    if delta.baseline_rmse_ms is not None and delta.current_rmse_ms is not None:
        chips.append(f"t-x RMSE: {delta.baseline_rmse_ms:.2f} → {delta.current_rmse_ms:.2f} ms")
    if delta.baseline_vs30_m_s is not None and delta.current_vs30_m_s is not None:
        chips.append(f"Vs30: {delta.baseline_vs30_m_s:.1f} → {delta.current_vs30_m_s:.1f} m/s")
    if delta.baseline_soil_class and delta.current_soil_class:
        chips.append(f"TBDY: {delta.baseline_soil_class} → {delta.current_soil_class}")

    chip_str = "  |  ".join(chips)
    return (
        "<div style='background:#faf5ff;border:1px solid #d8b4fe;border-left:4px solid #9333ea;"
        "border-radius:6px;padding:8px 12px;margin-bottom:8px;display:flex;"
        "justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;'>"
        f"<span style='font-size:12px;font-weight:700;color:#7e22ce;'>"
        f"{html.escape(t('hil_delta_title', lang))}</span>"
        f"<span style='font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
        f"font-size:12px;font-weight:600;color:#0f172a;'>{html.escape(chip_str)}</span>"
        "</div>"
    )


def picks_to_csv(pick_response: dict[str, Any]) -> str:
    """Export `/api/v1/pick` results to a clean CSV pick table for Excel/SeisImager/ReflexW."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "channel",
            "offset_m",
            "sta_lta_ms",
            "aic_ms",
            "hybrid_ms",
            "confidence",
            "status",
            "manual_override",
            "muted",
        ]
    )
    for item in pick_response.get("picks", []):
        idx = int(item["trace_index"])
        status = str(item.get("flagged_reason") or item.get("confidence_level") or "ok")
        writer.writerow(
            [
                idx + 1,
                f"{item['offset_m']:.3f}" if item.get("offset_m") is not None else "",
                f"{item['sta_lta_ms']:.3f}" if item.get("sta_lta_ms") is not None else "",
                f"{item['aic_ms']:.3f}" if item.get("aic_ms") is not None else "",
                f"{item['final_pick_ms']:.3f}" if item.get("final_pick_ms") is not None else "",
                f"{float(item.get('confidence_score', 0.0)):.4f}",
                status,
                bool(item.get("is_manual_override", False)),
                bool(item.get("is_muted", False)),
            ]
        )
    return buf.getvalue()
