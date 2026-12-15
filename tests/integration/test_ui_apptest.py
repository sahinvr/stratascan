"""Integration tests for the StrataScan Streamlit workstation via AppTest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from stratascan.ui import client as ui_client_mod


class _StubAPIClient:
    """In-memory mock replacement for StrataScanAPIClient that records API calls."""

    instances: list[_StubAPIClient] = []
    health_calls: int = 0
    pick_calls: list[dict[str, Any]] = []
    spectrum_calls: list[dict[str, Any]] = []
    model_calls: list[dict[str, Any]] = []
    report_calls: list[dict[str, Any]] = []

    def __init__(self, base_url: str | None = None, **_kwargs: Any) -> None:
        self.base_url = base_url or "http://stub-api:8000"
        _StubAPIClient.instances.append(self)

    @classmethod
    def reset_logs(cls) -> None:
        cls.instances.clear()
        cls.health_calls = 0
        cls.pick_calls.clear()
        cls.spectrum_calls.clear()
        cls.model_calls.clear()
        cls.report_calls.clear()

    def health(self) -> dict[str, Any]:
        _StubAPIClient.health_calls += 1
        return {
            "status": "ok",
            "version": "0.3.0",
            "environment": "test",
            "model_loaded": True,
            "model_name": "first_break_lgbm_p.txt",
            "models_loaded": {"P": True, "SH": True},
        }

    def pick(self, payload: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        _StubAPIClient.pick_calls.append(dict(payload))
        wave_type = payload.get("wave_type", "P")
        n_traces = 8
        n_samples = 120
        fs = 2000.0
        offsets = [float(2 * (i + 1)) for i in range(n_traces)]
        overrides = {int(k): float(v) for k, v in payload.get("manual_overrides_ms", {}).items()}
        muted = {int(x) for x in payload.get("muted_traces", [])}

        picks = []
        raw_traces = []
        proc_traces = []
        probs = []
        t_axis = np.arange(n_samples, dtype=np.float64) / fs
        for i in range(n_traces):
            base_ms = 6.0 + offsets[i] * (2.5 if wave_type == "SH" else 1.2)
            is_muted = i in muted
            is_ov = i in overrides and not is_muted
            final_ms = None if is_muted else (overrides[i] if is_ov else base_ms)
            picks.append(
                {
                    "trace_index": i,
                    "offset_m": offsets[i],
                    "sta_lta_ms": base_ms + 0.5,
                    "aic_ms": base_ms - 0.3,
                    "ml_ms": base_ms + 0.1,
                    "final_pick_ms": final_ms,
                    "confidence_score": 0.92 if not is_muted else 0.0,
                    "confidence_level": "high" if not is_muted else "low",
                    "flagged_reason": "user_muted" if is_muted else None,
                    "local_snr_db": 18.0,
                    "physics_residual_ms": 0.1,
                    "is_manual_override": is_ov,
                    "is_muted": is_muted,
                }
            )
            wave = np.sin(2.0 * np.pi * 60.0 * np.maximum(t_axis - base_ms / 1000.0, 0.0))
            wave = np.where(t_axis >= base_ms / 1000.0, wave, 0.0)
            raw_traces.append(np.round(wave, 5).tolist())
            proc_traces.append(np.round(wave, 5).tolist())
            probs.append(np.zeros(n_samples, dtype=np.float64).tolist())

        return {
            "source_name": f"stub_{wave_type.lower()}.sgy",
            "file_format": "SEGY",
            "n_traces": n_traces,
            "n_samples": n_samples,
            "sampling_rate_hz": fs,
            "start_time_s": 0.0,
            "offsets_m": offsets,
            "dead_trace_indices": [],
            "corrupted_trace_indices": [],
            "muted_trace_indices": sorted(muted),
            "picks": picks,
            "warnings": [],
            "raw_traces": raw_traces,
            "processed_traces": proc_traces,
            "ml_probabilities": probs,
        }

    def spectrum(self, payload: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        _StubAPIClient.spectrum_calls.append(dict(payload))
        freqs = np.linspace(0.0, 250.0, 32).tolist()
        return {
            "source_name": "stub.sgy",
            "sampling_rate_hz": 2000.0,
            "n_traces_used": 8,
            "frequencies_hz": freqs,
            "raw_power_db": [-10.0] * 32,
            "processed_power_db": [-20.0] * 32,
            "dominant_freq_raw_hz": 50.0,
            "dominant_freq_processed_hz": 60.0,
            "spectrogram_trace_index": int(payload.get("trace_index", 0)),
            "spectrogram_times_ms": [0.0, 30.0, 60.0],
            "spectrogram_frequencies_hz": [20.0, 60.0, 120.0],
            "spectrogram_power_db": [[-20.0] * 3 for _ in range(3)],
        }

    def model(self, payload: dict[str, Any]) -> dict[str, Any]:
        _StubAPIClient.model_calls.append(dict(payload))
        wave_type = payload.get("wave_type", "P")
        offsets = [float(x) for x in payload["offsets_m"]]
        obs = [float(t) if t is not None else 10.0 for t in payload["pick_times_ms"]]
        is_sh = wave_type == "SH"
        layers = [
            {
                "layer_index": 1,
                "wave_type": wave_type,
                "velocity_m_s": 368.0 if is_sh else 520.0,
                "thickness_m": None,
                "top_depth_m": 0.0,
                "bottom_depth_m": None,
                "intercept_time_s": 0.0,
                "vp_m_s": None if is_sh else 520.0,
                "vs_m_s": 368.0 if is_sh else None,
                "is_measured_vs": is_sh,
                "is_empirical_estimate": False,
            }
        ]
        vs30 = (
            {
                "vs30_m_s": 368.0,
                "resolved_depth_m": 30.0,
                "extrapolated": False,
                "extrapolated_thickness_m": 0.0,
                "extrapolation_method": "none",
                "is_measured_vs": True,
                "is_empirical_estimate": False,
                "warnings": [],
            }
            if is_sh
            else None
        )
        return {
            "wave_type": wave_type,
            "n_layers": 1,
            "resolved_depth_m": 30.0 if is_sh else 0.0,
            "trigger_delay_s": 0.0,
            "crossover_distances_m": [],
            "offsets_m": offsets,
            "observed_times_ms": obs,
            "predicted_times_ms": obs,
            "layer_assignments": [0] * len(offsets),
            "rmse_ms": 0.4,
            "mae_ms": 0.3,
            "r_squared": 0.995,
            "is_measured_vs": is_sh,
            "is_empirical_estimate": False,
            "layers": layers,
            "vs30": vs30,
            "warnings": [],
        }

    def report(self, payload: dict[str, Any]) -> dict[str, Any]:
        _StubAPIClient.report_calls.append(dict(payload))
        return {
            "report": {
                "standard": "TBDY 2018 (Table 16.1)",
                "site_id": payload.get("site_id", "SITE-01"),
                "classification": {
                    "soil_class": "ZC",
                    "base_vs30_class": "ZC",
                    "vs30_m_s": 368.0,
                    "vs30_threshold_rule": "360 <= Vs30 <= 760",
                    "description_tr": "Çok sıkı kum, çakıl ve sert kil",
                    "description_en": "Very dense sand, gravel, and hard clay",
                    "requires_site_specific_study": False,
                },
                "vs30_m_s": 368.0,
                "resolved_depth_m": 30.0,
                "extrapolated_to_30m": False,
                "extrapolated_thickness_m": 0.0,
                "extrapolation_method": "none",
                "is_measured_vs": True,
                "is_empirical_vs_estimate": False,
                "code_compliance_status": "measured_vs_full_30m_compliant",
                "layers": [],
                "warnings": [],
            },
            "markdown_summary": "### TBDY 2018 Summary: ZC",
        }

    def report_pdf(self, _payload: dict[str, Any]) -> bytes:
        return b"%PDF-1.4\n%%EOF"


def test_streamlit_apptest_workflows_and_state_bugfixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AppTest initial render, language switch, picker_mode, HIL mute/reset, & SH preset."""
    _StubAPIClient.reset_logs()
    monkeypatch.setattr(ui_client_mod, "StrataScanAPIClient", _StubAPIClient)

    app_path = Path(__file__).resolve().parents[2] / "src" / "stratascan" / "ui" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    assert _StubAPIClient.health_calls == 1
    assert _StubAPIClient.pick_calls[-1]["wave_type"] == "P"
    assert _StubAPIClient.pick_calls[-1]["picker_mode"] == "hybrid"
    assert len(_StubAPIClient.spectrum_calls) == 1

    # 1. Switch language EN -> TR; health & spectrum caches must prevent extra redundant calls
    lang_radio = next(r for r in at.radio if r.key == "lang_selector")
    lang_radio.set_value("tr").run()
    assert not at.exception
    assert _StubAPIClient.health_calls == 1
    assert len(_StubAPIClient.spectrum_calls) == 1

    # 2. Navigating trace selection must NOT re-trigger /api/v1/spectrum
    next_btn = next(b for b in at.button if "Sonraki" in b.label)
    next_btn.click().run()
    assert not at.exception
    assert len(_StubAPIClient.spectrum_calls) == 1

    # 3. Mute active trace + Apply -> muted_traces updates; Reset All Edits clears state & checkbox
    mute_chk = next(c for c in at.checkbox if str(c.key).startswith("hil_mute_"))
    mute_chk.set_value(True)
    apply_btn = next(b for b in at.button if "Uygula" in b.label)
    apply_btn.click().run()
    assert not at.exception
    assert len(list(at.session_state["muted_traces"])) == 1

    reset_btn = next(b for b in at.button if b.key == "btn_reset_hil")
    reset_btn.click().run()
    assert not at.exception
    assert list(at.session_state["muted_traces"]) == []
    reset_mute_chk = next(c for c in at.checkbox if str(c.key).startswith("hil_mute_"))
    assert reset_mute_chk.value is False

    # 4. Switch picker_mode -> aic_physics and check payload sent to API
    pm_sel = next(s for s in at.selectbox if s.key == "picker_mode_select")
    pm_sel.set_value("aic_physics").run()
    assert not at.exception
    assert _StubAPIClient.pick_calls[-1]["picker_mode"] == "aic_physics"

    # 5. Click SH preset -> wave_type becomes SH and TBDY 2018 /report is invoked cleanly
    sh_btn = next(b for b in at.button if b.key == "btn_preset_sh")
    sh_btn.click().run()
    assert not at.exception
    assert _StubAPIClient.pick_calls[-1]["wave_type"] == "SH"
    assert len(_StubAPIClient.report_calls) >= 1
