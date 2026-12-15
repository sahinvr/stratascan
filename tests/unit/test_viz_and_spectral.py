"""Unit tests for FFT/STFT spectral utilities and Plotly/Matplotlib seismic visualizations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import pytest

from stratascan.io.synthetic import LayerModel, SyntheticConfig, generate_synthetic_gather
from stratascan.modeling.refraction import RefractionConfig, fit_refraction_model
from stratascan.modeling.vs30 import VsLayer, compute_vs30
from stratascan.picking.ensemble import pick_gather_ensemble
from stratascan.preprocessing.filters import PreprocessingConfig, preprocess_gather
from stratascan.viz.seismic_plots import (
    SeismicDisplayConfig,
    SeismicViewMode,
    export_gather_png,
    plot_average_spectrum,
    plot_seismic_gather,
    plot_single_trace_xai,
    plot_tx_and_velocity_model,
)
from stratascan.viz.spectral import (
    compute_average_fft_spectrum,
    compute_trace_spectrogram,
)


def test_average_fft_spectrum_shows_50hz_notch_suppression() -> None:
    """Average FFT spectrum should detect 50 Hz hum in raw data and suppression after notch."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=12,
            record_length_s=0.5,
            dominant_freq_hz=95.0,
            snr_db=18.0,
            add_mains_hum=True,
            mains_freq_hz=50.0,
            mains_hum_ratio=0.50,
            apply_far_offset_attenuation=False,
            dead_trace_indices=(4,),
            corrupted_trace_indices=(),
            seed=808,
        )
    )
    prep = preprocess_gather(syn.gather, PreprocessingConfig(notch_freq_hz=50.0))
    spec = compute_average_fft_spectrum(
        syn.gather.traces,
        prep.gather.traces,
        sampling_rate_hz=syn.gather.sampling_rate_hz,
        valid_mask=prep.qc.valid_mask,
        max_freq_hz=250.0,
    )

    assert spec.n_traces_used == 11  # Dead trace excluded
    assert spec.frequencies_hz[0] == pytest.approx(0.0)
    assert spec.frequencies_hz[-1] <= 250.0
    assert np.all(np.isfinite(spec.raw_power_db))
    assert np.all(np.isfinite(spec.processed_power_db))

    idx_50 = int(np.argmin(np.abs(spec.frequencies_hz - 50.0)))
    assert spec.processed_power_db[idx_50] < spec.raw_power_db[idx_50] - 10.0

    fig = plot_average_spectrum(spec)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2


def test_compute_trace_spectrogram_dimensions_and_bounds() -> None:
    """STFT spectrogram should return valid frequency/time grids and dB <= 0.0."""
    syn = generate_synthetic_gather(
        SyntheticConfig(n_traces=4, snr_db=15.0, dead_trace_indices=(), seed=809)
    )
    stft = compute_trace_spectrogram(
        syn.gather.traces[0],
        sampling_rate_hz=syn.gather.sampling_rate_hz,
        trace_index=0,
        max_freq_hz=200.0,
    )
    assert stft.power_db.shape == (stft.frequencies_hz.size, stft.times_s.size)
    assert stft.frequencies_hz[-1] <= 200.0
    assert float(np.max(stft.power_db)) == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.isfinite(stft.power_db))


@pytest.mark.parametrize("view_mode", ["wiggle", "density", "hybrid"])
def test_plot_seismic_gather_modes_orientation_and_overlays(view_mode: SeismicViewMode) -> None:
    """All 3 seismogram view modes orient t=0 at top and include pick/override overlays."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=12,
            snr_db=14.0,
            dead_trace_indices=(5,),
            corrupted_trace_indices=(),
            seed=810,
        )
    )
    ens = pick_gather_ensemble(syn.gather)
    cfg = SeismicDisplayConfig(
        view_mode=view_mode,
        gain=1.2,
        clip_percentile=98.0,
        time_window_ms=(0.0, 150.0),
    )
    fig = plot_seismic_gather(
        syn.gather,
        ensemble_result=ens,
        display_config=cfg,
        manual_overrides_ms={3: 35.0},
    )

    assert isinstance(fig, go.Figure)
    # Geophysical convention: t = 0 at top -> y-axis range is [t_max, t_min]
    y_range = list(fig.layout.yaxis.range)
    assert y_range[0] > y_range[1]
    assert y_range[0] == pytest.approx(150.0)
    assert y_range[1] == pytest.approx(0.0)

    trace_names = {t.name for t in fig.data if getattr(t, "name", None)}
    assert "STA/LTA" in trace_names
    assert "AIC" in trace_names
    assert "Manual HIL Override" in trace_names
    assert "Dead / Corrupted Channel" in trace_names


def test_plot_single_trace_xai_and_tx_velocity_model() -> None:
    """XAI 4-panel figure and t-x / 2D velocity-depth figure should render with 30 m Vs30 line."""
    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=16,
            layer_model=LayerModel(velocities_m_s=(420.0, 1300.0), thicknesses_m=(4.5,)),
            snr_db=16.0,
            dead_trace_indices=(),
            corrupted_trace_indices=(),
            seed=811,
        )
    )
    prep = preprocess_gather(syn.gather)
    ens = pick_gather_ensemble(syn.gather)

    xai_fig = plot_single_trace_xai(
        prep.gather.traces[0],
        sampling_rate_hz=syn.gather.sampling_rate_hz,
        trace_index=0,
        trace_raw=syn.gather.traces[0],
        ml_probabilities=ens.ml_result.probabilities[0],
        sta_lta_pick_ms=float(ens.sta_lta_result.pick_times_s[0] * 1000.0),
        aic_pick_ms=float(ens.aic_result.pick_times_s[0] * 1000.0),
        final_pick_ms=float(ens.pick_times_s[0] * 1000.0),
        confidence_level=ens.confidence_levels[0],
    )
    assert isinstance(xai_fig, go.Figure)
    assert len(xai_fig.data) >= 6

    model = fit_refraction_model(
        syn.gather.offsets_m,
        ens.pick_times_s,
        wave_type="P",
        valid_mask=ens.valid_mask,
        config=RefractionConfig(n_layers=2, trigger_delay_s=0.015),
    )
    vs30_res = compute_vs30([VsLayer(thickness_m=10.0, vs_m_s=350.0), VsLayer(None, 700.0)])
    tx_fig = plot_tx_and_velocity_model(model, vs30_result=vs30_res)
    assert isinstance(tx_fig, go.Figure)
    # Right panel depth axis must point downward (max_depth > 0)
    y2_range = list(tx_fig.layout.yaxis2.range)
    assert y2_range[0] > y2_range[1]
    assert y2_range[0] >= 30.0


def test_export_gather_png_300dpi_bytes_and_file(tmp_path: Path) -> None:
    """Headless 300 DPI Matplotlib export should produce valid PNG bytes and save to disk."""
    syn = generate_synthetic_gather(
        SyntheticConfig(n_traces=12, snr_db=15.0, dead_trace_indices=(), seed=812)
    )
    ens = pick_gather_ensemble(syn.gather)
    out_file = tmp_path / "seismogram_300dpi.png"
    png_bytes = export_gather_png(
        syn.gather,
        ensemble_result=ens,
        display_config=SeismicDisplayConfig(view_mode="hybrid"),
        dpi=300,
        output_path=out_file,
    )

    # PNG magic header signature
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) > 10_000
    assert out_file.exists()
    assert out_file.read_bytes() == png_bytes


def test_build_engineering_pdf_report_tr_and_en_with_embedded_figures() -> None:
    """PDF generator must render valid multi-page EN/TR Unicode PDFs with 300 DPI figures."""
    from stratascan.standards.tbdy2018 import SiteSpecialConditions, build_tbdy2018_report
    from stratascan.viz.pdf_report import (
        PDFReportInput,
        PDFReportLayer,
        build_engineering_pdf_report,
    )
    from stratascan.viz.seismic_plots import export_velocity_model_png

    syn = generate_synthetic_gather(
        SyntheticConfig(n_traces=12, snr_db=15.0, dead_trace_indices=(5,), seed=813)
    )
    ens = pick_gather_ensemble(syn.gather)
    seis_png = export_gather_png(syn.gather, ensemble_result=ens, dpi=150)

    offsets = np.linspace(2.0, 48.0, 12, dtype=np.float64)
    obs_ms = offsets / 350.0 * 1000.0
    vel_png = export_velocity_model_png(
        offsets_m=offsets,
        observed_times_ms=obs_ms,
        predicted_times_ms=obs_ms,
        layers=(
            {
                "layer_index": 1,
                "top_depth_m": 0.0,
                "bottom_depth_m": 10.0,
                "thickness_m": 10.0,
                "velocity_m_s": 280.0,
            },
            {
                "layer_index": 2,
                "top_depth_m": 10.0,
                "bottom_depth_m": None,
                "thickness_m": None,
                "velocity_m_s": 560.0,
            },
        ),
        wave_type="SH",
        rmse_ms=0.85,
        r_squared=0.996,
        vs30_m_s=420.0,
        dpi=150,
    )
    assert vel_png[:8] == b"\x89PNG\r\n\x1a\n"

    vs30_res = compute_vs30([VsLayer(thickness_m=10.0, vs_m_s=280.0), VsLayer(None, 560.0)])
    tbdy_rep = build_tbdy2018_report(
        vs30_res,
        special_conditions=SiteSpecialConditions(),
        site_id="İSTANBUL-ŞİŞLİ-01",
    )

    # Turkish SH-Wave full TBDY 2018 2-page PDF (tests full Turkish Unicode glyph set)
    pdf_tr = build_engineering_pdf_report(
        PDFReportInput(
            site_id="İSTANBUL-ŞİŞLİ-01",
            source_name="saha_kaydı_24ch.sg2",
            wave_type="SH",
            lang="tr",
            n_traces=12,
            n_picked=11,
            dead_channels=(5,),
            manual_overrides_count=1,
            rmse_ms=0.85,
            r_squared=0.996,
            layers=(
                PDFReportLayer(1, 0.0, 10.0, 10.0, 280.0, "SH", 280.0, True, False),
                PDFReportLayer(2, 10.0, None, None, 560.0, "SH", 560.0, True, False),
            ),
            tbdy_report=tbdy_rep,
            xai_summary="Kanal 6 ölü kanal olarak dışlandı; 30 m harmonik ortalama ZC sınıfı.",
            warnings=("1B yatay tabaka varsayımı geçerlidir.",),
            seismogram_png=seis_png,
            velocity_png=vel_png,
        )
    )
    assert pdf_tr[:5] == b"%PDF-"
    assert len(pdf_tr) > 20_000

    # English P-Wave Vp-only PDF (must respect SPEC 5.1 guard without TBDY report)
    pdf_en_p = build_engineering_pdf_report(
        PDFReportInput(
            site_id="FIELD-P-01",
            source_name="refrapy_ex2_shot1.dat",
            wave_type="P",
            lang="en",
            n_traces=24,
            n_picked=24,
            layers=(PDFReportLayer(1, 0.0, None, None, 371.0, "P", None, False, False),),
            tbdy_report=None,
            velocity_png=vel_png,
        )
    )
    assert pdf_en_p[:5] == b"%PDF-"
    assert len(pdf_en_p) > 10_000


def test_xai_panel4_windowed_aic_and_dynamic_notch_marker() -> None:
    """XAI Panel 4 AIC minimum must match pick_trace_aic and spectrum notch line must be dynamic."""
    from stratascan.io.reader import read_seismic_file
    from stratascan.picking.aic import pick_trace_aic

    real_seg2 = Path(__file__).resolve().parents[2] / "data" / "sample" / "refrapy_ex2_shot1.dat"
    gather = read_seismic_file(real_seg2)
    prep = preprocess_gather(gather, PreprocessingConfig(zero_phase=False, notch_freq_hz=60.0))

    trace = prep.gather.traces[0]
    _, aic_s, _ = pick_trace_aic(trace, sampling_rate_hz=gather.sampling_rate_hz)
    fig_xai = plot_single_trace_xai(
        trace,
        sampling_rate_hz=gather.sampling_rate_hz,
        trace_index=0,
        aic_pick_ms=aic_s * 1000.0,
    )
    aic_trace = next(tr for tr in fig_xai.data if tr.name == "AIC (norm, min=pick)")
    aic_y = np.asarray(aic_trace.y, dtype=np.float64)
    aic_x = np.asarray(aic_trace.x, dtype=np.float64)
    finite_idx = np.flatnonzero(np.isfinite(aic_y))
    assert finite_idx.size > 5
    min_ms = float(aic_x[finite_idx[int(np.argmin(aic_y[finite_idx]))]])
    assert min_ms == pytest.approx(aic_s * 1000.0, abs=0.3)

    # Dynamic notch line checks
    spec = compute_average_fft_spectrum(
        gather.traces,
        prep.gather.traces,
        sampling_rate_hz=gather.sampling_rate_hz,
        valid_mask=prep.qc.valid_mask,
        max_freq_hz=250.0,
    )
    fig_off = plot_average_spectrum(spec, notch_freq_hz=None)
    fig_60 = plot_average_spectrum(spec, notch_freq_hz=60.0)
    assert len(fig_off.layout.shapes) == 0
    assert len(fig_60.layout.shapes) == 1
    assert any("60 Hz" in (ann.text or "") for ann in fig_60.layout.annotations)


def test_reverse_shot_pcolormesh_and_tanh_soft_clipping() -> None:
    """Reverse-shot offsets and tanh soft_clip=True must render valid Plotly & 300 DPI PNG."""
    from dataclasses import replace

    from stratascan.viz.seismic_plots import _apply_display_clip

    # Verify tanh soft-clipping compresses extreme peaks smoothly while keeping small arrivals
    arr = np.array([[0.05, 10.0, -10.0]], dtype=np.float64)
    soft = _apply_display_clip(arr, gain=1.0, clip_val=1.0, soft_clip=True)
    hard = _apply_display_clip(arr, gain=1.0, clip_val=1.0, soft_clip=False)
    assert soft[0, 1] < 1.0 and soft[0, 1] > 0.99
    assert hard[0, 1] == pytest.approx(1.0)
    assert soft[0, 0] == pytest.approx(np.tanh(0.05), rel=1e-4)

    # Reverse-shot gather (offsets descending 100 m -> 12 m)
    syn = generate_synthetic_gather(
        SyntheticConfig(n_traces=12, snr_db=15.0, dead_trace_indices=(), seed=811)
    )
    rev_offsets = syn.gather.offsets_m[::-1].copy()
    rev_traces = syn.gather.traces[::-1].copy()
    rev_gather = replace(syn.gather, traces=rev_traces, offsets_m=rev_offsets)

    cfg = SeismicDisplayConfig(view_mode="hybrid", soft_clip=True, gain=1.5)
    fig = plot_seismic_gather(rev_gather, display_config=cfg)
    assert isinstance(fig, go.Figure)
    png = export_gather_png(rev_gather, display_config=cfg, dpi=150)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_dynamic_pdf_zf_warnings_and_tall_png_pagination() -> None:
    """Dynamic PDF handles long ZF/meta headers, all warnings, and Figure 2 page overflow."""
    import io
    import re

    from PIL import Image

    from stratascan.modeling.vs30 import VsLayer, compute_vs30
    from stratascan.standards.tbdy2018 import SiteSpecialConditions, build_tbdy2018_report
    from stratascan.viz.pdf_report import (
        PDFReportInput,
        PDFReportLayer,
        _scaled_png_dimensions_mm,
        build_engineering_pdf_report,
    )

    vs30_res = compute_vs30(
        [VsLayer(thickness_m=15.0, vs_m_s=190.0), VsLayer(thickness_m=None, vs_m_s=310.0)],
        is_measured_vs=False,
        is_empirical_estimate=True,
    )
    rep = build_tbdy2018_report(
        vs30_res,
        special_conditions=SiteSpecialConditions(liquefaction_potential=True),
        site_id="İSTANBUL-KADIKÖY-BH04-LONG-ZF-ID",
    )

    # Tall portrait PNG (1000x1600) so Figure 1 + Figure 2 genuinely overflow onto Page 3
    buf = io.BytesIO()
    Image.new("RGB", (1000, 1600), color=(220, 230, 240)).save(buf, format="PNG")
    tall_png = buf.getvalue()
    rw, rh = _scaled_png_dimensions_mm(tall_png, max_w_mm=186.0, max_h_mm=115.0)
    assert rh == pytest.approx(115.0)
    assert rw == pytest.approx(115.0 * (1000.0 / 1600.0), rel=1e-3)

    many_warnings = tuple(f"Ek mühendislik uyarısı numarası #{k}" for k in range(1, 13))
    pdf_bytes = build_engineering_pdf_report(
        PDFReportInput(
            site_id="İSTANBUL-KADIKÖY-BH04-LONG-ZF-ID",
            source_name="2026_04_12_kadikoy_line04_shot12_reverse_very_long_filename.segy",
            wave_type="P",
            lang="tr",
            n_traces=24,
            n_picked=22,
            tbdy_report=rep,
            layers=(
                PDFReportLayer(1, 0.0, 15.0, 15.0, 380.0, "P", 190.0, False, True),
                PDFReportLayer(2, 15.0, None, None, 620.0, "P", 310.0, False, True),
            ),
            warnings=many_warnings,
            seismogram_png=tall_png,
            velocity_png=tall_png,
        )
    )
    assert pdf_bytes[:5] == b"%PDF-"
    page_count = len(re.findall(rb"/Type\s*/Page\b", pdf_bytes))
    assert page_count >= 3, f"Expected >= 3 pages on tall Figure 2 overflow, got {page_count}"

    # Shallow SH profile (>5 m extrap into <=760 m/s) also renders valid Turkish PDF cleanly
    vs30_shallow = compute_vs30(
        [VsLayer(thickness_m=15.0, vs_m_s=210.0), VsLayer(thickness_m=None, vs_m_s=450.0)],
        is_measured_vs=True,
        is_empirical_estimate=False,
    )
    rep_shallow = build_tbdy2018_report(vs30_shallow, site_id="SHALLOW-SH-01")
    pdf_shallow = build_engineering_pdf_report(
        PDFReportInput(
            site_id="SHALLOW-SH-01",
            source_name="sh_test.sg2",
            wave_type="SH",
            lang="tr",
            n_traces=24,
            n_picked=24,
            tbdy_report=rep_shallow,
        )
    )
    assert pdf_shallow[:5] == b"%PDF-"

    # plot_single_trace_xai respects start_time_s offset so positive DELAY aligns waveform & picks
    x = np.sin(np.linspace(0.0, 12.0, 200))
    fig_xai = plot_single_trace_xai(
        x, sampling_rate_hz=1000.0, trace_index=0, start_time_s=0.050, final_pick_ms=70.0
    )
    wave_x = np.asarray(fig_xai.data[0].x, dtype=np.float64)
    assert float(wave_x[0]) == pytest.approx(50.0)
    assert float(wave_x[-1]) == pytest.approx(249.0)


def test_static_plots_decoupled_from_plotly_and_pdf_hardening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """static_plots stays Plotly-free; pdf_report handles C0/non-BMP, shallow+ZF, and banner."""
    import subprocess
    import sys

    from stratascan.modeling.vs30 import VsLayer, compute_vs30
    from stratascan.standards.tbdy2018 import SiteSpecialConditions, build_tbdy2018_report
    from stratascan.viz import pdf_report

    # 1. Verify stratascan.viz.static_plots imports cleanly without loading plotly
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['plotly'] = None; "
                "import stratascan.viz.static_plots as sp; "
                "assert hasattr(sp, 'export_velocity_model_png')"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"static_plots imported plotly unexpectedly: {proc.stderr}"

    # 2. _safe_text strips C0/DEL control characters and non-BMP emojis without DejaVu crash
    sanitized = pdf_report._safe_text("Site\x00-\x1f\x7f 🌍 Subsurface\tReport")
    assert sanitized == "Site - Subsurface Report"

    # 3. Spy on PDF text calls to verify shallow+ZF co-warning, KPI overflow, and unverified banner
    rendered_texts: list[str] = []
    orig_multi_cell = pdf_report._StrataScanPDF.multi_cell
    orig_cell = pdf_report._StrataScanPDF.cell

    def _spy_multi_cell(self: object, *args: object, **kwargs: object) -> object:
        if len(args) >= 3 and isinstance(args[2], str):
            rendered_texts.append(args[2])
        elif isinstance(kwargs.get("text"), str):
            rendered_texts.append(str(kwargs["text"]))
        return orig_multi_cell(self, *args, **kwargs)  # type: ignore[arg-type]

    def _spy_cell(self: object, *args: object, **kwargs: object) -> object:
        if len(args) >= 3 and isinstance(args[2], str):
            rendered_texts.append(args[2])
        elif isinstance(kwargs.get("text"), str):
            rendered_texts.append(str(kwargs["text"]))
        return orig_cell(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pdf_report._StrataScanPDF, "multi_cell", _spy_multi_cell)
    monkeypatch.setattr(pdf_report._StrataScanPDF, "cell", _spy_cell)

    vs30_shallow = compute_vs30(
        [VsLayer(thickness_m=15.0, vs_m_s=190.0), VsLayer(thickness_m=None, vs_m_s=310.0)],
        is_measured_vs=True,
        is_empirical_estimate=False,
    )
    rep_shallow_zf = build_tbdy2018_report(
        vs30_shallow,
        special_conditions=SiteSpecialConditions(liquefaction_potential=True),
        site_id="ZF\x00-\U0001f680-SHALLOW",
    )
    pdf_bytes = pdf_report.build_engineering_pdf_report(
        pdf_report.PDFReportInput(
            site_id="ZF\x00-\U0001f680-SHALLOW",
            source_name="very_long_source_" + ("x" * 90) + ".sg2",
            wave_type="SH",
            lang="en",
            n_traces=24,
            n_picked=24,
            dead_channels=tuple(range(1, 20)),
            muted_channels=tuple(range(20, 35)),
            manual_overrides_count=9999,
            rmse_ms=1.23,
            r_squared=0.987,
            tbdy_report=rep_shallow_zf,
            unverified_client_report=True,
        )
    )
    assert pdf_bytes[:5] == b"%PDF-"
    joined = "\n".join(rendered_texts)
    assert "CLIENT-SUPPLIED (UNVERIFIED MODEL)" in joined
    assert "MANDATORY SITE-SPECIFIC STUDY (ZF)" in joined
    assert "Shallow profile (>5 m" in joined


def test_plotly_gather_sorts_split_spread_heatmap_and_emits_customdata() -> None:
    """Split-spread Plotly heatmap must sort x ascending and scatter markers carry customdata."""
    from stratascan.io.reader import SeismicGather, TraceMetadata
    from stratascan.io.synthetic import SyntheticConfig, generate_synthetic_gather
    from stratascan.picking.ensemble import pick_gather_ensemble

    syn = generate_synthetic_gather(SyntheticConfig(n_traces=12, seed=42)).gather
    # Construct unsorted split-spread signed offsets via trace metadata
    unsigned = np.array([10.0, 6.0, 2.0, 4.0, 8.0, 12.0, 12.0, 8.0, 4.0, 2.0, 6.0, 10.0])
    signed_rx = np.array([10.0, 6.0, 2.0, -4.0, -8.0, -12.0, 12.0, 8.0, 4.0, -2.0, -6.0, -10.0])
    meta = tuple(
        TraceMetadata(
            channel_index=i,
            channel_number=i + 1,
            offset_m=float(unsigned[i]),
            source_x_m=0.0,
            receiver_x_m=float(signed_rx[i]),
        )
        for i in range(12)
    )
    split_gather = SeismicGather(
        traces=syn.traces[:12],
        sampling_rate_hz=syn.sampling_rate_hz,
        offsets_m=unsigned,
        trace_metadata=meta,
        source_path=None,
        file_format="SYNTHETIC",
    )
    ens = pick_gather_ensemble(split_gather)
    fig = plot_seismic_gather(split_gather, ensemble_result=ens)
    heatmap = next(tr for tr in fig.data if tr.type == "heatmap")
    hx = np.asarray(heatmap.x, dtype=np.float64)
    assert np.all(np.diff(hx) > 0), f"Heatmap x must be strictly sorted, got {hx}"
    scatter_with_cd = [tr for tr in fig.data if getattr(tr, "customdata", None) is not None]
    assert len(scatter_with_cd) >= 1
