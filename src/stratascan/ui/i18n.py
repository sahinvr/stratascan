"""Bilingual (EN / TR) translation dictionary for the StrataScan Streamlit workstation."""

from __future__ import annotations

from typing import Literal

Language = Literal["en", "tr"]

TRANSLATIONS: dict[Language, dict[str, str]] = {
    "en": {
        "app_subtitle": "Near-Surface Seismic Processing & TBDY 2018 Workstation",
        "api_ready": "API & LightGBM Ready",
        "api_no_model": "API Ready (Model Missing)",
        "api_offline": "API Offline",
        "api_offline_help": (
            "FastAPI backend is unreachable at `{url}`. Start it in a terminal with:\n\n"
            "```bash\nuvicorn stratascan.api.main:app --host 127.0.0.1 --port 8000\n```"
        ),
        "wave_p": "P-Wave",
        "wave_sh": "SH-Wave",
        "sidebar_presets": "Demo Scenarios (1-Click)",
        "preset_sample": "Sample Field (24ch SEG-Y)",
        "preset_real_field": "Real Field SEG-2 — Ground Roll",
        "preset_urban": "Harsh Urban (3 dB + 50 Hz + 2 Dead)",
        "preset_sh": "SH Shear-Wave (Full TBDY 2018)",
        "sidebar_source": "Data Input",
        "source_mode_preset": "Preset Scenario",
        "source_mode_upload": "Upload SEG-2 / SEG-Y",
        "source_mode_custom": "Custom Synthetic",
        "upload_label": "Upload .sgy / .segy / .sg2 / .dat",
        "wave_type_label": "Wave Type",
        "sidebar_filters": "Signal Preprocessing",
        "bandpass_label": "Bandpass (Hz)",
        "notch_label": "Mains Power-Line Notch",
        "notch_off": "Off",
        "notch_50": "50 Hz",
        "notch_60": "60 Hz",
        "zero_phase_label": "Zero-Phase Filter (sosfiltfilt)",
        "agc_label": "AGC Normalization",
        "sidebar_display": "Seismogram Display",
        "view_mode_label": "Render Mode",
        "view_hybrid": "Hybrid (Density + Wiggle)",
        "view_wiggle": "Wiggle + Variable Area",
        "view_density": "Bipolar Density (p98)",
        "gain_label": "Display Gain",
        "clip_label": "Contrast Clip Percentile",
        "time_window_label": "Time Window (ms)",
        "overlay_sta": "STA/LTA",
        "overlay_aic": "AIC",
        "overlay_hybrid": "Hybrid+Physics",
        "tab_seismogram": "1. Seismogram & HIL ({picked}/{total})",
        "tab_spectrum": "2. Spectrum & XAI ({notch})",
        "tab_model": "3. Velocity & TBDY ({status})",
        "tab_export": "4. Report & Export",
        "compare_mode": "Waveform View",
        "compare_processed": "Processed",
        "compare_raw": "Raw",
        "compare_side": "Side-by-Side",
        "qc_ribbon_title": "Channel QC Health Ribbon (click a pick marker or select below)",
        "hil_inspector": "Quick Trace Inspector & Human-in-the-Loop Correction",
        "flagged_only": "Flagged / Low-Confidence Traces Only",
        "select_trace": "Selected Trace",
        "prev_trace": "Prev",
        "next_trace": "Next",
        "manual_pick_ms": "Manual Pick Override (ms)",
        "mute_trace": "Mute Trace (Exclude from Model)",
        "apply_recompute": "Apply & Recompute",
        "reset_changes": "Reset All Edits",
        "hil_delta_title": "HIL Live Impact (Before -> After)",
        "no_hil_edits": "No manual HIL edits active — showing automatic Hybrid+Physics baseline.",
        "xai_card_title": "Why This Decision? (Deterministic XAI)",
        "spectrum_title": "Raw vs. Processed Average FFT Power Spectrum",
        "xai_trace_title": "Single-Trace Explainable AI (XAI) Inspection",
        "model_layers_label": "Refraction Layers",
        "trigger_delay_label": "Shot Trigger Delay (t0)",
        "trigger_fixed_0": "Fixed t0 = 0 ms (Field Default)",
        "trigger_auto": "Auto-estimate t0",
        "p_wave_guard_title": "Geophysical Integrity Guard (SPEC 5.1)",
        "p_wave_guard_body": (
            "Active dataset is **P-wave (`Vp`)**. Computing code-compliant `Vs30` or TBDY 2018 "
            "site class directly from `Vp` is physically invalid. Switch to **SH Shear-Wave** "
            "for measured `Vs`, or explicitly enable a preliminary empirical `Vp -> Vs` estimate."
        ),
        "allow_empirical_label": (
            "Enable preliminary empirical Vp -> Vs estimate (non-code-compliant)"
        ),
        "vp_vs_ratio_label": "Empirical Vp / Vs Ratio",
        "special_conditions_title": "TBDY 2018 Special Site Conditions (ZF / ZE Triggers)",
        "cond_liquefaction": "Liquefaction potential (ZF)",
        "cond_collapsible": "Collapsible / highly sensitive clay (ZF)",
        "cond_peat": "Peat / high-organic clay thickness (m) [>3 m -> ZF]",
        "cond_pi50": "High-plasticity (PI > 50) clay thickness (m) [>8 m -> ZF]",
        "cond_soft35": "Very thick soft-to-medium clay (m) [>35 m -> ZF]",
        "cond_soft35_cu": "Thick clay (>35 m) undrained shear cu (kPa) [<50 kPa -> ZF, 0 = unset]",
        "cond_ze_thickness": "Soft clay thickness (m) [>3 m -> ZE]",
        "cond_ze_pi": "Soft clay plasticity index PI [>20] (0 = unset)",
        "cond_ze_w": "Soft clay water content w (%) [>=40] (0 = unset)",
        "cond_ze_cu": "Soft clay undrained shear cu (kPa) [<25] (0 = unset)",
        "site_id_label": "Site ID",
        "tbdy_gauge_title": "TBDY 2018 Table 16.1 Vs30 Boundary Proximity Scale",
        "layer_table_title": "Modeled Subsurface Velocity Layers",
        "export_title": "Download Engineering Deliverables",
        "generate_exports": "Generate 300 DPI PNG & PDF Report",
        "exports_lazy_hint": (
            "Click above to render the 300 DPI Matplotlib seismogram and build the printable PDF."
        ),
        "dl_json": "Download TBDY 2018 JSON",
        "dl_md": "Download Markdown Report",
        "dl_pdf": "Download PDF Report",
        "dl_png": "Download 300 DPI PNG",
        "dl_csv": "Download CSV Pick Table",
        "no_report_p_wave": (
            "TBDY 2018 JSON/Markdown report requires measured `Vs30` (SH-Wave preset) or an "
            "explicitly enabled empirical `Vp -> Vs` estimate in Tab 3. Printable P-wave PDF, "
            "300 DPI PNG, and CSV exports are available immediately above."
        ),
        "md_preview": "Markdown Report Preview",
        "csv_preview": "CSV Pick Table Preview",
        "custom_snr": "SNR (dB)",
        "custom_wavelet": "Wavelet",
        "custom_seed": "Seed",
    },
    "tr": {
        "app_subtitle": "Yakın-Yüzey Sismik İşleme ve TBDY 2018 İş İstasyonu",
        "api_ready": "API ve LightGBM Hazır",
        "api_no_model": "API Hazır (Model Eksik)",
        "api_offline": "API Kapalı",
        "api_offline_help": (
            "FastAPI arka ucuna `{url}` adresinden ulaşılamıyor. Bir terminalde başlatın:\n\n"
            "```bash\nuvicorn stratascan.api.main:app --host 127.0.0.1 --port 8000\n```"
        ),
        "wave_p": "P-Dalgası",
        "wave_sh": "SH-Dalgası",
        "sidebar_presets": "Tek Tıkla Demo Senaryoları",
        "preset_sample": "Örnek Saha (24 Kanal SEG-Y)",
        "preset_real_field": "Gerçek Saha SEG-2 — Yüzey Dalgası",
        "preset_urban": "Zorlu Şehir İçi (3 dB + 50 Hz + 2 Ölü)",
        "preset_sh": "SH Kayma Dalgası (Tam TBDY 2018)",
        "sidebar_source": "Veri Kaynağı",
        "source_mode_preset": "Hazır Senaryo",
        "source_mode_upload": "SEG-2 / SEG-Y Yükle",
        "source_mode_custom": "Özel Sentetik",
        "upload_label": ".sgy / .segy / .sg2 / .dat Yükle",
        "wave_type_label": "Dalga Tipi",
        "sidebar_filters": "Sinyal Ön İşleme",
        "bandpass_label": "Bandpass (Hz)",
        "notch_label": "Şebeke Notch Filtresi",
        "notch_off": "Kapalı",
        "notch_50": "50 Hz",
        "notch_60": "60 Hz",
        "zero_phase_label": "Sıfır-Faz Filtre (sosfiltfilt)",
        "agc_label": "AGC Normalizasyonu",
        "sidebar_display": "Sismogram Görünümü",
        "view_mode_label": "Çizim Modu",
        "view_hybrid": "Hibrit (Density + Wiggle)",
        "view_wiggle": "Wiggle + Variable Area",
        "view_density": "Bipolar Density (p98)",
        "gain_label": "Kazanç (Gain)",
        "clip_label": "Kontrast Kırpma Yüzdeliği",
        "time_window_label": "Zaman Penceresi (ms)",
        "overlay_sta": "STA/LTA",
        "overlay_aic": "AIC",
        "overlay_hybrid": "Hybrid+Physics",
        "tab_seismogram": "1. Sismogram & HIL ({picked}/{total})",
        "tab_spectrum": "2. Spektrum & XAI ({notch})",
        "tab_model": "3. Hız Modeli & TBDY ({status})",
        "tab_export": "4. Rapor & Dışa Aktarım",
        "compare_mode": "Dalgaformu Görünümü",
        "compare_processed": "İşlenmiş",
        "compare_raw": "Ham",
        "compare_side": "Yan Yana",
        "qc_ribbon_title": "Kanal Sağlık Şeridi (pik noktasına tıklayın veya aşağıdan seçin)",
        "hil_inspector": "Hızlı İz İnceleyici & Human-in-the-Loop Düzeltme",
        "flagged_only": "Yalnızca Bayraklı / Düşük Güvenli İzler",
        "select_trace": "Seçili İz",
        "prev_trace": "Önceki",
        "next_trace": "Sonraki",
        "manual_pick_ms": "Manuel Pick Düzeltme (ms)",
        "mute_trace": "İzi Kapat / Mute (Modelden Dışla)",
        "apply_recompute": "Uygula & Yeniden Hesapla",
        "reset_changes": "Değişiklikleri Sıfırla",
        "hil_delta_title": "HIL Canlı Fark (Önce -> Sonra)",
        "no_hil_edits": (
            "Aktif manuel düzenleme yok — otomatik Hybrid+Physics referansı gösteriliyor."
        ),
        "xai_card_title": "Neden Bu Karar? (Deterministik XAI)",
        "spectrum_title": "Ham vs. İşlenmiş Ortalama FFT Güç Spektrumu",
        "xai_trace_title": "Tek İz Açıklanabilir Yapay Zeka (XAI) İncelemesi",
        "model_layers_label": "Kırılma Katman Sayısı",
        "trigger_delay_label": "Atış Tetik Gecikmesi (t0)",
        "trigger_fixed_0": "Sabit t0 = 0 ms (Saha Varsayılanı)",
        "trigger_auto": "Otomatik t0 Tahmini",
        "p_wave_guard_title": "Jeofizik Bütünlük Koruması (SPEC 5.1)",
        "p_wave_guard_body": (
            "Aktif veri **P-dalgası (`Vp`)** kaydıdır. `Vp` değerlerinden doğrudan yönetmeliğe "
            "uygun `Vs30` veya TBDY 2018 zemin sınıfı üretmek fiziksel olarak geçersizdir. "
            "Ölçülmüş `Vs` için **SH Kayma Dalgası** senaryosuna geçin veya aşağıdan açık onayla "
            "ön-değerlendirme amaçlı ampirik `Vp -> Vs` tahminini etkinleştirin."
        ),
        "allow_empirical_label": "Ön-değerlendirme amaçlı ampirik Vp -> Vs tahminini etkinleştir",
        "vp_vs_ratio_label": "Ampirik Vp / Vs Oranı",
        "special_conditions_title": "TBDY 2018 Özel Zemin Koşulları (ZF / ZE Tetikleyicileri)",
        "cond_liquefaction": "Sıvılaşma potansiyeli (ZF)",
        "cond_collapsible": "Göçebilir / yüksek hassasiyetli kil (ZF)",
        "cond_peat": "Turba / organik kil kalınlığı (m) [>3 m -> ZF]",
        "cond_pi50": "Yüksek plastisiteli (PI > 50) kil kalınlığı (m) [>8 m -> ZF]",
        "cond_soft35": "Çok kalın yumuşak-orta katı kil (m) [>35 m -> ZF]",
        "cond_soft35_cu": "Kalın kil (>35 m) drenajsız kayma cu (kPa) [<50 -> ZF, 0 = yok]",
        "cond_ze_thickness": "Yumuşak kil kalınlığı (m) [>3 m -> ZE]",
        "cond_ze_pi": "Yumuşak kil plastisite indisi PI [>20] (0 = tanımsız)",
        "cond_ze_w": "Yumuşak kil su içeriği w (%) [>=40] (0 = tanımsız)",
        "cond_ze_cu": "Yumuşak kil drenajsız kayma cu (kPa) [<25] (0 = tanımsız)",
        "site_id_label": "Saha Kodu",
        "tbdy_gauge_title": "TBDY 2018 Tablo 16.1 Vs30 Eşik Ölçeği",
        "layer_table_title": "Modellenen Yeraltı Hız Katmanları",
        "export_title": "Mühendislik Çıktılarını İndir",
        "generate_exports": "300 DPI PNG ve PDF Raporu Oluştur",
        "exports_lazy_hint": (
            "300 DPI sismogram PNG ve baskıya hazır PDF oluşturmak için yukarıdaki düğmeye basın."
        ),
        "dl_json": "TBDY 2018 JSON İndir",
        "dl_md": "Markdown Rapor İndir",
        "dl_pdf": "PDF Rapor İndir",
        "dl_png": "300 DPI PNG İndir",
        "dl_csv": "CSV Pick Tablosu İndir",
        "no_report_p_wave": (
            "TBDY 2018 JSON/Markdown raporu için ölçülmüş `Vs30` (SH Kayma Dalgası) veya "
            "Sekme 3'te açık onaylı ampirik `Vp -> Vs` tahmini gerekir. Baskıya hazır P-dalgası "
            "PDF, 300 DPI PNG ve CSV çıktıları yukarıdan hemen indirilebilir."
        ),
        "md_preview": "Markdown Rapor Önizleme",
        "csv_preview": "CSV Pick Tablosu Önizleme",
        "custom_snr": "SNR (dB)",
        "custom_wavelet": "Dalgacık",
        "custom_seed": "Seed",
    },
}


def t(key: str, lang: Language = "en", **kwargs: object) -> str:
    """Resolve a localized UI string with optional `.format(...)` placeholders."""
    table = TRANSLATIONS.get(lang, TRANSLATIONS["en"])
    template = table.get(key, TRANSLATIONS["en"].get(key, key))
    return template.format(**kwargs) if kwargs else template
