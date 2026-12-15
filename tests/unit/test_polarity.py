"""Unit & API tests for B2 SH-wave +/- polarity reversal stacking."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from stratascan.api.main import create_app
from stratascan.config import Settings
from stratascan.io.reader import SeismicValidationError, write_segy
from stratascan.io.synthetic import LayerModel, SyntheticConfig, generate_synthetic_gather
from stratascan.picking.ensemble import EnsembleConfig, pick_gather_ensemble
from stratascan.preprocessing.polarity import combine_sh_polarity_gathers


def test_sh_polarity_subtraction_cancels_p_precursor_and_improves_mae() -> None:
    """(S+ - S-)/2 must cancel common-mode P leakage and cut SH picking error sharply."""
    sh_model = LayerModel(velocities_m_s=(180.0, 420.0), thicknesses_m=(6.0,))
    p_model = LayerModel(velocities_m_s=(650.0, 1600.0), thicknesses_m=(6.0,))

    syn_sh_pos = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=16,
            near_offset_m=2.0,
            receiver_spacing_m=2.0,
            sampling_rate_hz=2000.0,
            record_length_s=0.40,
            layer_model=sh_model,
            dominant_freq_hz=30.0,
            polarity=1,
            snr_db=14.0,
            add_mains_hum=False,
            dead_trace_probability=0.0,
            corrupted_trace_probability=0.0,
            seed=501,
        )
    )
    syn_sh_neg = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=16,
            near_offset_m=2.0,
            receiver_spacing_m=2.0,
            sampling_rate_hz=2000.0,
            record_length_s=0.40,
            layer_model=sh_model,
            dominant_freq_hz=30.0,
            polarity=-1,
            snr_db=14.0,
            add_mains_hum=False,
            dead_trace_probability=0.0,
            corrupted_trace_probability=0.0,
            seed=502,
        )
    )
    # Strong common-mode P-wave leakage arriving much earlier with identical polarity on S+ & S-
    syn_p_leak = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=16,
            near_offset_m=2.0,
            receiver_spacing_m=2.0,
            sampling_rate_hz=2000.0,
            record_length_s=0.40,
            layer_model=p_model,
            dominant_freq_hz=60.0,
            polarity=1,
            snr_db=25.0,
            add_mains_hum=False,
            dead_trace_probability=0.0,
            corrupted_trace_probability=0.0,
            seed=503,
        )
    )
    p_wave = 1.2 * syn_p_leak.gather.traces
    g_pos = replace(syn_sh_pos.gather, traces=syn_sh_pos.gather.traces + p_wave)
    g_neg = replace(syn_sh_neg.gather, traces=syn_sh_neg.gather.traces + p_wave)

    res = combine_sh_polarity_gathers(g_pos, g_neg, align_trigger_lag=False)
    assert res.lag_samples == 0

    # Compare SH first-break MAE before vs after polarity subtraction (classical aic_physics)
    cfg = EnsembleConfig(wave_type="SH", picker_mode="aic_physics")
    raw_pick = pick_gather_ensemble(g_pos, config=cfg, ml_picker=None)
    stacked_pick = pick_gather_ensemble(res.sh_gather, config=cfg, ml_picker=None)

    mae_raw_ms = float(np.mean(np.abs(raw_pick.pick_times_s - syn_sh_pos.first_breaks_s)) * 1000.0)
    mae_stk_ms = float(
        np.mean(np.abs(stacked_pick.pick_times_s - syn_sh_pos.first_breaks_s)) * 1000.0
    )
    assert mae_stk_ms < mae_raw_ms * 0.5, (
        f"Expected >50% SH MAE reduction after polarity stacking, "
        f"got raw={mae_raw_ms:.2f} ms vs stacked={mae_stk_ms:.2f} ms"
    )

    # Validation guard on mismatched trace count
    bad_neg = replace(g_neg, traces=g_neg.traces[:8], offsets_m=g_neg.offsets_m[:8])
    with pytest.raises(SeismicValidationError, match="trace-count mismatch"):
        combine_sh_polarity_gathers(g_pos, bad_neg)


def test_sh_polarity_api_endpoint_upload(tmp_path: Path) -> None:
    """POST /api/v1/pick/sh-polarity must accept S+/S- SEG-Y files and return SH picks."""
    sh_model = LayerModel(velocities_m_s=(200.0, 480.0), thicknesses_m=(6.0,))
    g_pos = generate_synthetic_gather(
        SyntheticConfig(n_traces=12, layer_model=sh_model, polarity=1, seed=601)
    ).gather
    g_neg = generate_synthetic_gather(
        SyntheticConfig(n_traces=12, layer_model=sh_model, polarity=-1, seed=602)
    ).gather

    p_pos = tmp_path / "sh_pos.sgy"
    p_neg = tmp_path / "sh_neg.sgy"
    write_segy(g_pos, p_pos)
    write_segy(g_neg, p_neg)

    app = create_app(settings=Settings(_env_file=None, env="test", log_level="WARNING"))  # type: ignore[call-arg]
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/pick/sh-polarity",
            files={
                "file_pos": ("sh_pos.sgy", p_pos.read_bytes(), "application/octet-stream"),
                "file_neg": ("sh_neg.sgy", p_neg.read_bytes(), "application/octet-stream"),
            },
            data={"options": '{"picker_mode": "aic_physics"}'},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["n_traces"] == 12
        assert sum(1 for p in body["picks"] if p["final_pick_ms"] is not None) >= 10
