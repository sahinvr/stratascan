"""Versioned FastAPI v1 routes for seismic picking, spectral analysis, modeling, and reporting."""

from __future__ import annotations

import base64
import binascii
import io
import json
import re
import struct
import tempfile
from importlib import resources
from pathlib import Path
from typing import Any, cast

import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from stratascan import __version__
from stratascan.api.schemas import (
    ExportPicksRequest,
    ExternalVsImportRequest,
    ExternalVsImportResponse,
    FilterParams,
    HealthResponse,
    ModelLayerSchema,
    ModelRequest,
    ModelResponse,
    PDFReportRequest,
    PickRequest,
    PickResponse,
    PlusMinusResponseSchema,
    ReciprocalPairSchema,
    ReportRequest,
    ReportResponse,
    SampleDatasetName,
    SpectrumRequest,
    SpectrumResponse,
    SurveyLineRequest,
    SurveyLineResponse,
    SyntheticPresetParams,
    TracePickItem,
    Vs30Response,
    VsLayerInput,
)
from stratascan.config import Settings
from stratascan.io.interop import (
    ShotPickRecord,
    export_seisimager_picks,
    export_sgt_picks,
    parse_external_vs_profile,
)
from stratascan.io.reader import (
    SeismicGather,
    SeismicValidationError,
    detect_seismic_format,
    read_seismic_file,
)
from stratascan.io.synthetic import LayerModel, SyntheticConfig, generate_synthetic_gather
from stratascan.modeling.refraction import (
    RefractionConfig,
    WaveType,
    estimate_vs_from_vp,
    fit_refraction_model,
)
from stratascan.modeling.survey_line import (
    LineShot,
    check_reciprocal_times,
    invert_plus_minus,
)
from stratascan.modeling.vs30 import (
    Vs30LayerContribution,
    Vs30Result,
    VsLayer,
    compute_vs30,
    compute_vs30_from_refraction_model,
)
from stratascan.picking.ensemble import EnsembleConfig, pick_gather_ensemble
from stratascan.picking.ml_picker import LightGBMFirstBreakPicker
from stratascan.preprocessing.filters import PreprocessingConfig, preprocess_gather
from stratascan.preprocessing.polarity import combine_sh_polarity_gathers
from stratascan.standards.tbdy2018 import (
    TBDY2018Report,
    build_tbdy2018_report,
    classify_tbdy2018,
)
from stratascan.viz.pdf_report import (
    PDFReportInput,
    PDFReportLayer,
    build_engineering_pdf_report,
)
from stratascan.viz.spectral import compute_average_fft_spectrum, compute_trace_spectrogram
from stratascan.viz.static_plots import export_velocity_model_png

router = APIRouter()


def _reject_non_finite(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{constant}' is not allowed.")


def _parse_json_strict(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_non_finite)


def _inline_json_schema_defs(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively inline `#/$defs/<Name>` pointers so OpenAPI paths are self-contained."""
    defs = dict(schema.get("$defs", {}))

    def _resolve(node: Any) -> Any:
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            def_name = ref.removeprefix("#/$defs/")
            target = defs.get(def_name)
            if isinstance(target, dict):
                merged = dict(_resolve(target))
                for k, v in node.items():
                    if k != "$ref":
                        merged[k] = _resolve(v)
                return merged
        return {k: _resolve(v) for k, v in node.items() if k != "$defs"}

    out = _resolve(schema)
    return cast(dict[str, Any], out)


def resolve_sample_path(filename: str, sample_dir: Path | None = None) -> Path:
    """Resolve sample dataset path across configured dir, repo checkout, and wheel assets."""
    if sample_dir is not None:
        cfg_candidate = Path(sample_dir) / filename
        if cfg_candidate.is_file():
            return cfg_candidate
    repo_candidate = Path(__file__).resolve().parents[3] / "data" / "sample" / filename
    if repo_candidate.is_file():
        return repo_candidate
    try:
        asset = resources.files("stratascan.assets.samples").joinpath(filename)
        if asset.is_file():
            return Path(str(asset))
    except (ModuleNotFoundError, FileNotFoundError, TypeError):
        pass
    raise FileNotFoundError(f"Bundled sample seismic file '{filename}' could not be located.")


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _to_preprocessing_config(
    params: FilterParams,
    *,
    wave_type: WaveType = "P",
) -> PreprocessingConfig:
    base = PreprocessingConfig.for_wave_type(wave_type)
    return PreprocessingConfig(
        detrend_mode=params.detrend_mode,
        notch_freq_hz=params.notch_freq_hz,
        notch_harmonics=params.notch_harmonics,
        notch_method=params.notch_method,
        bandpass_low_hz=(
            params.bandpass_low_hz
            if params.bandpass_low_hz is not None
            else base.bandpass_low_hz
        ),
        bandpass_high_hz=(
            params.bandpass_high_hz
            if params.bandpass_high_hz is not None
            else base.bandpass_high_hz
        ),
        bandpass_order=params.bandpass_order,
        zero_phase=params.zero_phase,
        normalization=params.normalization,
        agc_window_s=params.agc_window_s,
    )


def _load_gather_from_source(
    source: str,
    sample_name: SampleDatasetName,
    synthetic: SyntheticPresetParams,
    settings: Settings,
) -> tuple[SeismicGather, str]:
    if source == "sample":
        filename = (
            "refrapy_ex2_shot1.dat"
            if sample_name == "real_field_seg2"
            else "sample_refraction_24ch.sgy"
        )
        sample_path = resolve_sample_path(filename, sample_dir=settings.sample_data_dir)
        gather = read_seismic_file(sample_path, max_file_size_mb=float(settings.max_upload_mb))
        return gather, sample_path.name

    layer_model = (
        LayerModel(
            velocities_m_s=tuple(synthetic.velocities_m_s),
            thicknesses_m=tuple(synthetic.thicknesses_m or ()),
        )
        if synthetic.velocities_m_s is not None
        else LayerModel()
    )
    dead_indices = (
        tuple(synthetic.dead_trace_indices) if synthetic.dead_trace_indices is not None else None
    )

    syn = generate_synthetic_gather(
        SyntheticConfig(
            n_traces=synthetic.n_traces,
            near_offset_m=synthetic.near_offset_m,
            receiver_spacing_m=synthetic.receiver_spacing_m,
            sampling_rate_hz=synthetic.sampling_rate_hz,
            record_length_s=synthetic.record_length_s,
            layer_model=layer_model,
            snr_db=synthetic.snr_db,
            wavelet_type=synthetic.wavelet_type,
            dominant_freq_hz=synthetic.dominant_freq_hz,
            add_mains_hum=synthetic.add_mains_hum,
            mains_hum_ratio=synthetic.mains_hum_ratio,
            apply_far_offset_attenuation=synthetic.apply_far_offset_attenuation,
            dead_trace_indices=dead_indices,
            seed=synthetic.seed,
        )
    )
    return syn.gather, f"synthetic_snr{synthetic.snr_db:.0f}db_seed{synthetic.seed}"


async def _read_uploaded_gather(
    upload: UploadFile,
    settings: Settings,
) -> tuple[SeismicGather, str]:
    raw_name = upload.filename or "upload.sgy"
    base_name = Path(raw_name).name
    if not base_name:
        raise SeismicValidationError("Uploaded file must have a valid filename.")

    # Validate extension before truncating long stems or reading bytes
    detect_seismic_format(Path(base_name))
    ext = Path(base_name).suffix.lower()
    stem = Path(base_name).stem[: max(1, 128 - len(ext))]
    safe_name = f"{stem}{ext}"

    max_bytes = settings.max_upload_mb * 1024 * 1024
    payload = await upload.read(max_bytes + 1)
    if len(payload) == 0:
        raise SeismicValidationError("Uploaded seismic file is empty.")
    if len(payload) > max_bytes:
        raise SeismicValidationError(
            f"Uploaded file exceeds maximum allowed size ({settings.max_upload_mb} MB)."
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / f"upload{ext}"
        tmp_path.write_bytes(payload)
        gather = await run_in_threadpool(
            read_seismic_file,
            tmp_path,
            max_file_size_mb=float(settings.max_upload_mb),
        )

    return gather, safe_name


async def _parse_pick_input(
    request: Request,
    settings: Settings,
) -> tuple[SeismicGather, str, PickRequest]:
    content_type = request.headers.get("content-type", "").lower()

    if "multipart/form-data" in content_type:
        form = await request.form()
        try:
            raw_options = form.get("options")
            if isinstance(raw_options, str) and raw_options.strip():
                try:
                    opts_payload = _parse_json_strict(raw_options)
                    opts = PickRequest.model_validate(opts_payload)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise HTTPException(
                        status_code=422, detail=f"Invalid options JSON: {exc}"
                    ) from exc
                except ValidationError as exc:
                    raise HTTPException(status_code=422, detail=exc.errors()) from exc
            else:
                opts = PickRequest()

            uploaded = form.get("file")
            if isinstance(uploaded, UploadFile):
                gather, source_name = await _read_uploaded_gather(uploaded, settings)
                return gather, source_name, opts

            gather, source_name = await run_in_threadpool(
                _load_gather_from_source, opts.source, opts.sample_name, opts.synthetic, settings
            )
            return gather, source_name, opts
        finally:
            await form.close()

    # Default JSON mode (empty body falls back to PickRequest defaults)
    body_bytes = await request.body()
    if body_bytes.strip():
        try:
            payload = _parse_json_strict(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        opts = PickRequest.model_validate(payload)
    else:
        opts = PickRequest()

    gather, source_name = await run_in_threadpool(
        _load_gather_from_source, opts.source, opts.sample_name, opts.synthetic, settings
    )
    return gather, source_name, opts


async def _parse_spectrum_input(
    request: Request,
    settings: Settings,
) -> tuple[SeismicGather, str, SpectrumRequest]:
    content_type = request.headers.get("content-type", "").lower()

    if "multipart/form-data" in content_type:
        form = await request.form()
        try:
            raw_options = form.get("options")
            if isinstance(raw_options, str) and raw_options.strip():
                try:
                    opts_payload = _parse_json_strict(raw_options)
                    opts = SpectrumRequest.model_validate(opts_payload)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise HTTPException(
                        status_code=422, detail=f"Invalid options JSON: {exc}"
                    ) from exc
                except ValidationError as exc:
                    raise HTTPException(status_code=422, detail=exc.errors()) from exc
            else:
                opts = SpectrumRequest()

            uploaded = form.get("file")
            if isinstance(uploaded, UploadFile):
                gather, source_name = await _read_uploaded_gather(uploaded, settings)
                return gather, source_name, opts

            gather, source_name = await run_in_threadpool(
                _load_gather_from_source, opts.source, opts.sample_name, opts.synthetic, settings
            )
            return gather, source_name, opts
        finally:
            await form.close()

    body_bytes = await request.body()
    if body_bytes.strip():
        try:
            payload = _parse_json_strict(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        opts = SpectrumRequest.model_validate(payload)
    else:
        opts = SpectrumRequest()

    gather, source_name = await run_in_threadpool(
        _load_gather_from_source, opts.source, opts.sample_name, opts.synthetic, settings
    )
    return gather, source_name, opts


def _render_markdown_report(report: TBDY2018Report) -> str:
    """Format a deterministic engineering Markdown summary from `TBDY2018Report`."""
    cls = report.classification
    lines = [
        f"# StrataScan Geotechnical Site Report ({report.standard})",
        "",
        f"- **Site ID:** {report.site_id or 'Unspecified'}",
        f"- **Local Soil Class:** **{cls.soil_class.value}** (`{cls.vs30_threshold_rule}`)",
        f"- **Governing Parameter:** `{cls.governing_parameter}`",
        f"- **Description (TR):** {cls.description_tr}",
        f"- **Description (EN):** {cls.description_en}",
        f"- **Vs30:** `{report.vs30_m_s:.1f} m/s` "
        f"(Base: `{cls.base_vs30_class.value}`, Depth: `{report.resolved_depth_m:.1f} m`)",
        f"- **Extrapolated to 30 m:** `{'Yes' if report.extrapolated_to_30m else 'No'}` "
        f"(`{report.extrapolation_method}`, `+{report.extrapolated_thickness_m:.1f} m`)",
        f"- **Compliance Status:** `{report.code_compliance_status}`",
        f"- **Site-Specific Study Required (ZF):** "
        f"`{'YES' if cls.requires_site_specific_study else 'NO'}`",
    ]
    if cls.n60_30 is not None:
        n60_cls = cls.n60_30_class.value if cls.n60_30_class is not None else "-"
        lines.append(f"- **Borehole (N60)30:** `{cls.n60_30:.1f}` (Table 16.1 class: `{n60_cls}`)")
    if cls.cu_30_kpa is not None:
        cu_cls = cls.cu_30_class.value if cls.cu_30_class is not None else "-"
        lines.append(
            f"- **Borehole (cu)30:** `{cls.cu_30_kpa:.1f} kPa` (Table 16.1 class: `{cu_cls}`)"
        )
    if report.layers:
        lines.extend(
            [
                "",
                "## Velocity Profile Layers",
                "",
                "| Layer | Top (m) | Bottom (m) | Thickness (m) | Vs (m/s) | Measured Vs |",
                "| ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for layer in report.layers:
            bot = (
                f"{layer.bottom_depth_m:.2f}"
                if layer.bottom_depth_m is not None
                else "half-space"
            )
            thk = f"{layer.thickness_m:.2f}" if layer.thickness_m is not None else "-"
            vs = f"{layer.vs_m_s:.1f}" if layer.vs_m_s is not None else "-"
            lines.append(
                f"| {layer.layer_index} | {layer.top_depth_m:.2f} | {bot} | {thk} | {vs} | "
                f"{'Yes' if layer.is_measured_vs else 'No'} |"
            )

    if report.warnings:
        lines.extend(["", "## Engineering Warnings", ""])
        for warning in report.warnings:
            lines.append(f"- {warning}")

    return "\n".join(lines) + "\n"


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check(request: Request) -> HealthResponse:
    """Return service health and LightGBM model readiness."""
    settings = cast(Settings, request.app.state.settings)
    ml_pickers = cast(
        dict[str, LightGBMFirstBreakPicker],
        getattr(request.app.state, "ml_pickers", {}) or {},
    )
    picker = cast(LightGBMFirstBreakPicker | None, request.app.state.ml_picker)
    model_name = cast(str | None, getattr(request.app.state, "model_name", None))
    models_loaded = {
        "P": ml_pickers.get("P") is not None,
        "SH": ml_pickers.get("SH") is not None,
    }
    all_ready = all(models_loaded.values()) and (picker is not None)
    return HealthResponse(
        status="ok",
        version=__version__,
        environment=settings.env,
        model_loaded=all_ready,
        model_name=model_name if all_ready else None,
        models_loaded=models_loaded,
    )


@router.post(
    "/api/v1/pick",
    response_model=PickResponse,
    tags=["picking"],
    openapi_extra={
        "requestBody": {
            "required": False,
            "content": {
                "application/json": {
                    "schema": _inline_json_schema_defs(PickRequest.model_json_schema())
                },
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "file": {
                                "type": "string",
                                "format": "binary",
                                "description": (
                                    "SEG-Y (.sgy/.segy) or SEG-2 (.sg2/.seg2/.dat) file."
                                ),
                            },
                            "options": {
                                "type": "string",
                                "description": "Optional JSON-serialized PickRequest settings.",
                            },
                        },
                    }
                },
            },
        }
    },
)
async def pick_first_breaks(request: Request) -> PickResponse:
    """Run dual-phase preprocessing and Hybrid+Physics first-break picking.

    Accepts either `application/json` (for bundled sample / synthetic data) or
    `multipart/form-data` (`file` SEG-2/SEG-Y upload + optional `options` JSON field).
    """
    settings = cast(Settings, request.app.state.settings)
    gather, source_name, opts = await _parse_pick_input(request, settings)

    ml_pickers = cast(
        dict[str, LightGBMFirstBreakPicker],
        getattr(request.app.state, "ml_pickers", {}) or {},
    )
    picker: LightGBMFirstBreakPicker | None = None
    if opts.picker_mode == "hybrid":
        picker = ml_pickers.get(opts.wave_type)
        if picker is None:
            raise HTTPException(
                status_code=503,
                detail=f"LightGBM model artifact for wave_type={opts.wave_type} is not loaded.",
            )

    # Validate muted_traces and manual_overrides_ms indices and bounds BEFORE picking
    muted_set: set[int] = set()
    for tr_idx in opts.muted_traces:
        if tr_idx < 0 or tr_idx >= gather.n_traces:
            raise ValueError(
                f"Muted trace index {tr_idx} out of range [0, {gather.n_traces - 1}]."
            )
        muted_set.add(tr_idx)

    start_time_ms = gather.start_time_s * 1000.0
    end_time_ms = (gather.start_time_s + gather.duration_s) * 1000.0
    manual_overrides_s: dict[int, float] = {}
    for tr_idx, ov_ms in opts.manual_overrides_ms.items():
        if tr_idx < 0 or tr_idx >= gather.n_traces:
            raise ValueError(
                f"Manual override trace index {tr_idx} out of range [0, {gather.n_traces - 1}]."
            )
        if not np.isfinite(ov_ms) or ov_ms < start_time_ms or ov_ms > end_time_ms:
            raise ValueError(
                f"Manual override time {ov_ms} ms for trace {tr_idx} "
                f"must lie in [{start_time_ms:.2f}, {end_time_ms:.2f}]."
            )
        if tr_idx not in muted_set:
            manual_overrides_s[tr_idx] = float(ov_ms) / 1000.0

    prep_cfg = _to_preprocessing_config(opts.filters, wave_type=opts.wave_type)
    ens_res = await run_in_threadpool(
        pick_gather_ensemble,
        gather,
        config=EnsembleConfig(
            prep_config=prep_cfg,
            wave_type=opts.wave_type,
            picker_mode=opts.picker_mode,
        ),
        ml_picker=picker,
        muted_indices=muted_set,
        manual_overrides_s=manual_overrides_s,
    )

    items: list[TracePickItem] = []
    for i in range(gather.n_traces):
        is_muted = i in muted_set
        is_override = (i in manual_overrides_s) and not is_muted
        raw_final = float(ens_res.pick_times_s[i])
        final_ms = (raw_final * 1000.0) if np.isfinite(raw_final) else None
        conf_score = float(ens_res.confidence_scores[i])
        conf_level = ens_res.confidence_levels[i]
        reason = ens_res.flagged_reasons[i]

        sta_t = float(ens_res.sta_lta_result.pick_times_s[i])
        aic_t = float(ens_res.aic_result.pick_times_s[i])
        ml_t = float(ens_res.ml_result.picks.pick_times_s[i])

        items.append(
            TracePickItem(
                trace_index=i,
                offset_m=_finite_or_none(float(gather.offsets_m[i])),
                sta_lta_ms=(sta_t * 1000.0) if np.isfinite(sta_t) else None,
                aic_ms=(aic_t * 1000.0) if np.isfinite(aic_t) else None,
                ml_ms=(ml_t * 1000.0) if np.isfinite(ml_t) else None,
                final_pick_ms=final_ms,
                confidence_score=conf_score,
                confidence_level=conf_level,
                flagged_reason=reason,
                local_snr_db=_finite_or_none(float(ens_res.local_snr_db[i])),
                physics_residual_ms=_finite_or_none(float(ens_res.physics_residuals_ms[i])),
                is_manual_override=is_override,
                is_muted=is_muted,
            )
        )

    raw_traces_out: list[list[float]] | None = None
    proc_traces_out: list[list[float]] | None = None
    ml_probs_out: list[list[float]] | None = None
    if opts.include_waveforms:
        proc_arr = (
            ens_res.processed_traces
            if ens_res.processed_traces is not None
            else gather.traces
        )
        raw_traces_out = np.round(gather.traces, 5).tolist()
        proc_traces_out = np.round(proc_arr, 5).tolist()
        ml_probs_out = np.round(ens_res.ml_result.probabilities, 4).tolist()

    return PickResponse(
        source_name=source_name,
        file_format=gather.file_format,
        n_traces=gather.n_traces,
        n_samples=gather.n_samples,
        sampling_rate_hz=gather.sampling_rate_hz,
        start_time_s=gather.start_time_s,
        offsets_m=[_finite_or_none(float(x)) for x in gather.offsets_m],
        dead_trace_indices=list(ens_res.qc.dead_indices),
        corrupted_trace_indices=list(ens_res.qc.corrupted_indices),
        muted_trace_indices=sorted(muted_set),
        picks=items,
        warnings=list(gather.warnings),
        raw_traces=raw_traces_out,
        processed_traces=proc_traces_out,
        ml_probabilities=ml_probs_out,
    )


@router.post("/api/v1/pick/sh-polarity", response_model=PickResponse, tags=["picking"])
async def pick_sh_polarity_pair(request: Request) -> PickResponse:
    """Combine opposite-polarity SH blows (`file_pos`, `file_neg`) via `(S+ - S-)/2` and pick."""
    settings = cast(Settings, request.app.state.settings)
    form = await request.form()
    try:
        file_pos = form.get("file_pos")
        file_neg = form.get("file_neg")
        if not isinstance(file_pos, UploadFile) or not isinstance(file_neg, UploadFile):
            raise HTTPException(
                status_code=422,
                detail="Both multipart fields 'file_pos' (S+) and 'file_neg' (S-) are required.",
            )
        raw_options = form.get("options")
        if isinstance(raw_options, str) and raw_options.strip():
            try:
                opts_payload = _parse_json_strict(raw_options)
                if not isinstance(opts_payload, dict):
                    raise ValueError("options must be a JSON object.")
                opts = PickRequest.model_validate({**opts_payload, "wave_type": "SH"})
            except (json.JSONDecodeError, ValueError) as exc:
                raise HTTPException(
                    status_code=422, detail=f"Invalid options JSON: {exc}"
                ) from exc
            except ValidationError as exc:
                raise HTTPException(status_code=422, detail=exc.errors()) from exc
        else:
            opts = PickRequest(wave_type="SH")

        gather_pos, name_pos = await _read_uploaded_gather(file_pos, settings)
        gather_neg, name_neg = await _read_uploaded_gather(file_neg, settings)
    finally:
        await form.close()

    stack_res = await run_in_threadpool(combine_sh_polarity_gathers, gather_pos, gather_neg)
    gather = stack_res.sh_gather
    source_name = f"{name_pos} - {name_neg}"[:128]

    ml_pickers = cast(
        dict[str, LightGBMFirstBreakPicker],
        getattr(request.app.state, "ml_pickers", {}) or {},
    )
    picker: LightGBMFirstBreakPicker | None = None
    if opts.picker_mode == "hybrid":
        picker = ml_pickers.get("SH")
        if picker is None:
            raise HTTPException(
                status_code=503,
                detail="LightGBM model artifact for wave_type=SH is not loaded.",
            )

    prep_cfg = _to_preprocessing_config(opts.filters, wave_type="SH")
    ens_res = await run_in_threadpool(
        pick_gather_ensemble,
        gather,
        config=EnsembleConfig(
            prep_config=prep_cfg,
            wave_type="SH",
            picker_mode=opts.picker_mode,
        ),
        ml_picker=picker,
    )

    items: list[TracePickItem] = []
    for i in range(gather.n_traces):
        raw_final = float(ens_res.pick_times_s[i])
        sta_t = float(ens_res.sta_lta_result.pick_times_s[i])
        aic_t = float(ens_res.aic_result.pick_times_s[i])
        ml_t = float(ens_res.ml_result.picks.pick_times_s[i])
        items.append(
            TracePickItem(
                trace_index=i,
                offset_m=_finite_or_none(float(gather.offsets_m[i])),
                sta_lta_ms=(sta_t * 1000.0) if np.isfinite(sta_t) else None,
                aic_ms=(aic_t * 1000.0) if np.isfinite(aic_t) else None,
                ml_ms=(ml_t * 1000.0) if np.isfinite(ml_t) else None,
                final_pick_ms=(raw_final * 1000.0) if np.isfinite(raw_final) else None,
                confidence_score=float(ens_res.confidence_scores[i]),
                confidence_level=ens_res.confidence_levels[i],
                flagged_reason=ens_res.flagged_reasons[i],
                local_snr_db=_finite_or_none(float(ens_res.local_snr_db[i])),
                physics_residual_ms=_finite_or_none(float(ens_res.physics_residuals_ms[i])),
            )
        )

    raw_traces_out: list[list[float]] | None = None
    proc_traces_out: list[list[float]] | None = None
    ml_probs_out: list[list[float]] | None = None
    if opts.include_waveforms:
        proc_arr = (
            ens_res.processed_traces
            if ens_res.processed_traces is not None
            else gather.traces
        )
        raw_traces_out = np.round(gather.traces, 5).tolist()
        proc_traces_out = np.round(proc_arr, 5).tolist()
        ml_probs_out = np.round(ens_res.ml_result.probabilities, 4).tolist()

    return PickResponse(
        source_name=source_name,
        file_format=gather.file_format,
        n_traces=gather.n_traces,
        n_samples=gather.n_samples,
        sampling_rate_hz=gather.sampling_rate_hz,
        start_time_s=gather.start_time_s,
        offsets_m=[_finite_or_none(float(x)) for x in gather.offsets_m],
        dead_trace_indices=list(ens_res.qc.dead_indices),
        corrupted_trace_indices=list(ens_res.qc.corrupted_indices),
        muted_trace_indices=[],
        picks=items,
        warnings=list(gather.warnings),
        raw_traces=raw_traces_out,
        processed_traces=proc_traces_out,
        ml_probabilities=ml_probs_out,
    )


@router.post(
    "/api/v1/spectrum",
    response_model=SpectrumResponse,
    tags=["spectral"],
    openapi_extra={
        "requestBody": {
            "required": False,
            "content": {
                "application/json": {
                    "schema": _inline_json_schema_defs(SpectrumRequest.model_json_schema())
                },
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "file": {
                                "type": "string",
                                "format": "binary",
                                "description": (
                                    "SEG-Y (.sgy/.segy) or SEG-2 (.sg2/.seg2/.dat) file."
                                ),
                            },
                            "options": {
                                "type": "string",
                                "description": "Optional JSON-serialized SpectrumRequest settings.",
                            },
                        },
                    }
                },
            },
        }
    },
)
async def compute_spectrum_endpoint(request: Request) -> SpectrumResponse:
    """Compute gather-averaged raw vs. processed FFT power spectra and single-trace STFT."""
    settings = cast(Settings, request.app.state.settings)
    gather, source_name, opts = await _parse_spectrum_input(request, settings)

    if opts.trace_index >= gather.n_traces:
        raise ValueError(
            f"trace_index ({opts.trace_index}) out of range "
            f"for gather with {gather.n_traces} traces."
        )

    prep_cfg = _to_preprocessing_config(opts.filters, wave_type=opts.wave_type)
    prep_active = await run_in_threadpool(preprocess_gather, gather, prep_cfg)

    avg_spec = await run_in_threadpool(
        compute_average_fft_spectrum,
        gather.traces,
        prep_active.gather.traces,
        sampling_rate_hz=gather.sampling_rate_hz,
        valid_mask=prep_active.qc.valid_mask,
        max_freq_hz=opts.max_freq_hz,
    )
    stft = await run_in_threadpool(
        compute_trace_spectrogram,
        prep_active.gather.traces[opts.trace_index],
        sampling_rate_hz=gather.sampling_rate_hz,
        trace_index=opts.trace_index,
        max_freq_hz=opts.max_freq_hz,
    )

    return SpectrumResponse(
        source_name=source_name,
        sampling_rate_hz=gather.sampling_rate_hz,
        n_traces_used=avg_spec.n_traces_used,
        frequencies_hz=np.round(avg_spec.frequencies_hz, 3).tolist(),
        raw_power_db=np.round(avg_spec.raw_power_db, 3).tolist(),
        processed_power_db=np.round(avg_spec.processed_power_db, 3).tolist(),
        dominant_freq_raw_hz=avg_spec.dominant_freq_raw_hz,
        dominant_freq_processed_hz=avg_spec.dominant_freq_processed_hz,
        spectrogram_trace_index=stft.trace_index,
        spectrogram_times_ms=np.round(stft.times_s * 1000.0, 3).tolist(),
        spectrogram_frequencies_hz=np.round(stft.frequencies_hz, 3).tolist(),
        spectrogram_power_db=np.round(stft.power_db, 2).tolist(),
    )


@router.post("/api/v1/model", response_model=ModelResponse, tags=["modeling"])
async def fit_velocity_model_endpoint(payload: ModelRequest) -> ModelResponse:
    """Fit 1-3 layer refraction velocity-depth model and compute Vs30 respecting wave_type."""
    offsets = np.asarray(payload.offsets_m, dtype=np.float64)
    picks_s = np.asarray(
        [float(t) / 1000.0 if t is not None else float("nan") for t in payload.pick_times_ms],
        dtype=np.float64,
    )
    valid_mask = (
        np.asarray(payload.valid_mask, dtype=np.bool_)
        if payload.valid_mask is not None
        else None
    )

    ref_cfg = RefractionConfig(
        n_layers=payload.n_layers,
        trigger_delay_s=payload.trigger_delay_s,
    )
    model = await run_in_threadpool(
        fit_refraction_model,
        offsets_m=offsets,
        pick_times_s=picks_s,
        wave_type=payload.wave_type,
        valid_mask=valid_mask,
        config=ref_cfg,
    )

    vs30_out: Vs30Response | None = None
    if payload.wave_type == "SH":
        vs30_res = compute_vs30_from_refraction_model(model)
        vs30_out = Vs30Response(
            vs30_m_s=vs30_res.vs30_m_s,
            resolved_depth_m=vs30_res.resolved_depth_m,
            extrapolated=vs30_res.extrapolated,
            extrapolated_thickness_m=vs30_res.extrapolated_thickness_m,
            extrapolation_method=vs30_res.extrapolation_method,
            is_measured_vs=vs30_res.is_measured_vs,
            is_empirical_estimate=vs30_res.is_empirical_estimate,
            warnings=list(vs30_res.warnings),
        )
    elif payload.allow_empirical_vs:
        model = estimate_vs_from_vp(
            model,
            vp_vs_ratio=payload.vp_vs_ratio,
            poisson_ratio=payload.poisson_ratio,
        )
        vs30_res = compute_vs30_from_refraction_model(model, allow_empirical_vs=True)
        vs30_out = Vs30Response(
            vs30_m_s=vs30_res.vs30_m_s,
            resolved_depth_m=vs30_res.resolved_depth_m,
            extrapolated=vs30_res.extrapolated,
            extrapolated_thickness_m=vs30_res.extrapolated_thickness_m,
            extrapolation_method=vs30_res.extrapolation_method,
            is_measured_vs=vs30_res.is_measured_vs,
            is_empirical_estimate=vs30_res.is_empirical_estimate,
            warnings=list(vs30_res.warnings),
        )

    layers_out = [
        ModelLayerSchema(
            layer_index=layer.layer_index,
            wave_type=layer.wave_type,
            velocity_m_s=layer.velocity_m_s,
            thickness_m=layer.thickness_m,
            top_depth_m=layer.top_depth_m,
            bottom_depth_m=layer.bottom_depth_m,
            intercept_time_s=layer.intercept_time_s,
            vp_m_s=layer.vp_m_s,
            vs_m_s=layer.vs_m_s,
            is_measured_vs=layer.is_measured_vs,
            is_empirical_estimate=layer.is_empirical_estimate,
        )
        for layer in model.layers
    ]

    return ModelResponse(
        wave_type=model.wave_type,
        n_layers=model.n_layers,
        resolved_depth_m=model.resolved_depth_m,
        trigger_delay_s=model.trigger_delay_s,
        crossover_distances_m=list(model.crossover_distances_m),
        offsets_m=model.offsets_m.tolist(),
        observed_times_ms=(model.observed_times_s * 1000.0).tolist(),
        predicted_times_ms=(model.predicted_times_s * 1000.0).tolist(),
        layer_assignments=[int(x) for x in model.layer_assignments],
        rmse_ms=model.rmse_ms,
        mae_ms=model.mae_ms,
        r_squared=model.r_squared,
        is_measured_vs=model.is_measured_vs,
        is_empirical_estimate=model.is_empirical_estimate,
        layers=layers_out,
        vs30=vs30_out,
        warnings=list(model.warnings),
    )


@router.post("/api/v1/report", response_model=ReportResponse, tags=["standards"])
async def generate_tbdy2018_report_endpoint(payload: ReportRequest) -> ReportResponse:
    """Produce deterministic TBDY 2018 JSON report and Markdown engineering summary."""
    if payload.layers:
        vs_layers = [
            VsLayer(thickness_m=layer.thickness_m, vs_m_s=layer.vs_m_s)
            for layer in payload.layers
        ]
        vs30_res = compute_vs30(
            vs_layers,
            is_measured_vs=payload.is_measured_vs,
            is_empirical_estimate=payload.is_empirical_estimate,
        )
    else:
        assert payload.vs30_m_s is not None
        extrap = payload.resolved_depth_m < 30.0
        extrap_thick = max(30.0 - payload.resolved_depth_m, 0.0) if extrap else 0.0
        warns: list[str] = []
        if extrap:
            warns.append(
                f"Resolved depth ({payload.resolved_depth_m:.2f} m) is shallower than 30.0 m; "
                f"extrapolated across {extrap_thick:.2f} m."
            )
        if payload.is_empirical_estimate or not payload.is_measured_vs:
            warns.append("Vs30 derived from empirical estimate, not direct SH/MASW measurement.")
        vs30_res = Vs30Result(
            vs30_m_s=payload.vs30_m_s,
            target_depth_m=30.0,
            resolved_depth_m=payload.resolved_depth_m,
            total_travel_time_s=30.0 / payload.vs30_m_s,
            extrapolated=extrap,
            extrapolated_thickness_m=extrap_thick,
            extrapolation_method="bottom_layer_constant" if extrap else "none",
            contributions=(
                Vs30LayerContribution(
                    layer_index=1,
                    top_depth_m=0.0,
                    bottom_depth_m=30.0,
                    thickness_used_m=30.0,
                    vs_m_s=payload.vs30_m_s,
                    travel_time_s=30.0 / payload.vs30_m_s,
                    is_extrapolated=extrap,
                ),
            ),
            is_measured_vs=payload.is_measured_vs and not payload.is_empirical_estimate,
            is_empirical_estimate=payload.is_empirical_estimate,
            warnings=tuple(warns),
        )

    report = build_tbdy2018_report(
        vs30_res,
        n60_30=payload.n60_30,
        cu_30_kpa=payload.cu_30_kpa,
        special_conditions=payload.special_conditions,
        site_id=payload.site_id,
    )
    return ReportResponse(
        report=report,
        markdown_summary=_render_markdown_report(report),
    )


_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_MAX_PNG_DIM = 6000
_MAX_PNG_PIXELS = 25_000_000


def _validate_and_decode_png(b64_str: str, *, max_bytes: int) -> bytes:
    """Decode base64 PNG safely with size, magic-byte, and IHDR decompression-bomb guards."""
    max_b64_len = int(max_bytes * 4 / 3) + 64
    limit_mb = max_bytes / (1024 * 1024)
    if len(b64_str) > max_b64_len:
        raise ValueError(
            f"Encoded seismogram PNG exceeds maximum allowed size ({limit_mb:.1f} MB)."
        )
    try:
        raw = base64.b64decode(b64_str, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError(f"Invalid base64 seismogram PNG payload: {exc}") from exc

    if len(raw) > max_bytes:
        raise ValueError(
            f"Decoded seismogram PNG exceeds maximum allowed size ({limit_mb:.1f} MB)."
        )
    if len(raw) < 24 or raw[:8] != _PNG_MAGIC or raw[12:16] != b"IHDR":
        raise ValueError("Uploaded seismogram image is not a valid PNG (invalid signature/IHDR).")

    width, height = struct.unpack(">II", raw[16:24])
    if (
        width < 1
        or height < 1
        or width > _MAX_PNG_DIM
        or height > _MAX_PNG_DIM
        or (width * height) > _MAX_PNG_PIXELS
    ):
        raise ValueError(
            f"PNG image dimensions ({width}x{height}) exceed safety limits "
            f"(max {_MAX_PNG_DIM}x{_MAX_PNG_DIM}, {_MAX_PNG_PIXELS:,} pixels)."
        )
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise ValueError(
            f"Uploaded seismogram image is corrupted or unreadable: {exc}"
        ) from exc
    return raw


def _verify_and_build_pdf_tbdy_report(payload: PDFReportRequest) -> TBDY2018Report | None:
    """Recompute and verify TBDY 2018 classification deterministically on the server."""
    if payload.model is not None:
        is_p_wave_model = (
            payload.model.wave_type == "P"
            or payload.wave_type == "P"
            or any(ly.wave_type == "P" for ly in payload.model.layers)
        )
        claims_measured = payload.model.is_measured_vs or any(
            ly.is_measured_vs for ly in payload.model.layers
        )
        has_unmarked_p_vs = is_p_wave_model and (
            (payload.model.vs30 is not None and not payload.model.is_empirical_estimate)
            or any(
                ly.vs_m_s is not None and not ly.is_empirical_estimate
                for ly in payload.model.layers
            )
        )
        if is_p_wave_model and (claims_measured or has_unmarked_p_vs):
            raise HTTPException(
                status_code=422,
                detail=(
                    "P-wave (Vp) models cannot claim measured Vs "
                    "or code-compliant TBDY 2018 classification."
                ),
            )

        if payload.model.vs30 is None:
            if payload.tbdy_report is not None:
                raise HTTPException(
                    status_code=422,
                    detail="Cannot attach TBDY 2018 report to a P-wave (Vp-only) model.",
                )
            return None

        vs_layers = [
            VsLayer(thickness_m=ly.thickness_m, vs_m_s=ly.vs_m_s)
            for ly in payload.model.layers
            if ly.vs_m_s is not None
        ]
        if not vs_layers:
            raise HTTPException(
                status_code=422,
                detail="Model with Vs30 must contain valid shear-wave velocity layers.",
            )
        is_emp = payload.model.is_empirical_estimate or not payload.model.is_measured_vs
        vs30_res = compute_vs30(
            vs_layers,
            is_measured_vs=payload.model.is_measured_vs,
            is_empirical_estimate=is_emp,
        )
        if abs(vs30_res.vs30_m_s - payload.model.vs30.vs30_m_s) > 0.5:
            raise HTTPException(
                status_code=422,
                detail="Client model.vs30 conflicts with deterministic Vs30 computed from layers.",
            )
        verified = build_tbdy2018_report(
            vs30_res,
            n60_30=payload.n60_30,
            cu_30_kpa=payload.cu_30_kpa,
            special_conditions=payload.special_conditions,
            site_id=payload.site_id,
        )
        if payload.tbdy_report is not None and (
            payload.tbdy_report.classification.soil_class != verified.classification.soil_class
            or abs(payload.tbdy_report.vs30_m_s - verified.vs30_m_s) > 0.5
        ):
            raise HTTPException(
                status_code=422,
                detail="Client tbdy_report conflicts with deterministic server TBDY 2018 rules.",
            )
        return verified

    if payload.tbdy_report is None:
        return None

    client_rep = payload.tbdy_report
    if payload.wave_type == "P" and (
        client_rep.is_measured_vs
        or not client_rep.is_empirical_vs_estimate
        or any(ly.is_measured_vs for ly in client_rep.layers)
    ):
        raise HTTPException(
            status_code=422,
            detail="Cannot attach measured-Vs TBDY 2018 report to a P-wave request.",
        )

    expected_cls = classify_tbdy2018(
        client_rep.vs30_m_s,
        n60_30=payload.n60_30,
        cu_30_kpa=payload.cu_30_kpa,
        special_conditions=payload.special_conditions,
    )
    if client_rep.classification.soil_class != expected_cls.soil_class:
        raise HTTPException(
            status_code=422,
            detail="Client tbdy_report soil_class conflicts with deterministic TBDY 2018 rules.",
        )

    rep_layers = [
        VsLayer(thickness_m=ly.thickness_m, vs_m_s=ly.vs_m_s)
        for ly in client_rep.layers
        if ly.vs_m_s is not None
    ]
    if rep_layers:
        is_emp_standalone = client_rep.is_empirical_vs_estimate or not client_rep.is_measured_vs
        vs30_res = compute_vs30(
            rep_layers,
            is_measured_vs=client_rep.is_measured_vs,
            is_empirical_estimate=is_emp_standalone,
        )
        if abs(vs30_res.vs30_m_s - client_rep.vs30_m_s) > 0.5:
            raise HTTPException(
                status_code=422,
                detail="Client tbdy_report vs30_m_s is inconsistent with its layer velocities.",
            )
        return build_tbdy2018_report(
            vs30_res,
            n60_30=payload.n60_30,
            cu_30_kpa=payload.cu_30_kpa,
            special_conditions=payload.special_conditions,
            site_id=payload.site_id,
        )

    extrap = client_rep.resolved_depth_m < 30.0
    extrap_thick = max(30.0 - client_rep.resolved_depth_m, 0.0) if extrap else 0.0
    vs30_res = Vs30Result(
        vs30_m_s=client_rep.vs30_m_s,
        target_depth_m=30.0,
        resolved_depth_m=client_rep.resolved_depth_m,
        total_travel_time_s=30.0 / client_rep.vs30_m_s,
        extrapolated=extrap,
        extrapolated_thickness_m=extrap_thick,
        extrapolation_method="bottom_layer_constant" if extrap else "none",
        contributions=(
            Vs30LayerContribution(
                layer_index=1,
                top_depth_m=0.0,
                bottom_depth_m=30.0,
                thickness_used_m=30.0,
                vs_m_s=client_rep.vs30_m_s,
                travel_time_s=30.0 / client_rep.vs30_m_s,
                is_extrapolated=extrap,
            ),
        ),
        is_measured_vs=client_rep.is_measured_vs and not client_rep.is_empirical_vs_estimate,
        is_empirical_estimate=client_rep.is_empirical_vs_estimate,
        warnings=(),
    )
    return build_tbdy2018_report(
        vs30_res,
        n60_30=payload.n60_30,
        cu_30_kpa=payload.cu_30_kpa,
        special_conditions=payload.special_conditions,
        site_id=payload.site_id,
    )


def _render_pdf_sync(payload: PDFReportRequest, settings: Settings) -> bytes:
    """Verify TBDY report server-side, build velocity figure, and render printable PDF bytes."""
    seismogram_png: bytes | None = None
    if payload.seismogram_png_b64:
        max_img_bytes = int(settings.max_pdf_image_mb * 1024 * 1024)
        seismogram_png = _validate_and_decode_png(
            payload.seismogram_png_b64,
            max_bytes=max_img_bytes,
        )

    verified_tbdy = _verify_and_build_pdf_tbdy_report(payload)

    layers_pdf: list[PDFReportLayer] = []
    velocity_png: bytes | None = None
    rmse_ms: float | None = None
    r_squared: float | None = None
    warnings_list: list[str] = []

    if payload.model is not None:
        m = payload.model
        rmse_ms = m.rmse_ms
        r_squared = m.r_squared
        warnings_list.extend(m.warnings)
        for ly in m.layers:
            layers_pdf.append(
                PDFReportLayer(
                    layer_index=ly.layer_index,
                    top_depth_m=ly.top_depth_m,
                    bottom_depth_m=ly.bottom_depth_m,
                    thickness_m=ly.thickness_m,
                    velocity_m_s=ly.velocity_m_s,
                    wave_type=ly.wave_type,
                    vs_m_s=ly.vs_m_s,
                    is_measured_vs=ly.is_measured_vs,
                    is_empirical_estimate=ly.is_empirical_estimate,
                )
            )
        if (
            m.offsets_m
            and len(m.offsets_m) == len(m.observed_times_ms) == len(m.predicted_times_ms)
            and m.layers
        ):
            layer_dicts: tuple[dict[str, float | int | str | bool | None], ...] = tuple(
                ly.model_dump() for ly in m.layers
            )
            vs30_val = (
                verified_tbdy.vs30_m_s
                if verified_tbdy is not None
                else (m.vs30.vs30_m_s if m.vs30 is not None else None)
            )
            velocity_png = export_velocity_model_png(
                offsets_m=np.asarray(m.offsets_m, dtype=np.float64),
                observed_times_ms=np.asarray(m.observed_times_ms, dtype=np.float64),
                predicted_times_ms=np.asarray(m.predicted_times_ms, dtype=np.float64),
                layers=layer_dicts,
                wave_type=m.wave_type,
                crossover_distances_m=tuple(m.crossover_distances_m),
                rmse_ms=m.rmse_ms,
                r_squared=m.r_squared,
                vs30_m_s=vs30_val,
            )

    pdf_input = PDFReportInput(
        site_id=payload.site_id,
        source_name=payload.source_name,
        wave_type=payload.wave_type,
        lang=payload.lang,
        n_traces=payload.n_traces,
        n_picked=payload.n_picked,
        dead_channels=tuple(payload.dead_channels),
        muted_channels=tuple(payload.muted_channels),
        manual_overrides_count=payload.manual_overrides_count,
        rmse_ms=rmse_ms,
        r_squared=r_squared,
        layers=tuple(layers_pdf),
        tbdy_report=verified_tbdy,
        xai_summary=payload.xai_summary,
        audit_digest=payload.audit_digest,
        warnings=tuple(warnings_list),
        seismogram_png=seismogram_png,
        velocity_png=velocity_png,
        unverified_client_report=(payload.model is None and payload.tbdy_report is not None),
    )
    return build_engineering_pdf_report(pdf_input)


@router.post(
    "/api/v1/report/pdf",
    tags=["standards"],
    responses={
        200: {
            "content": {"application/pdf": {}},
            "description": "Printable 1-2 page bilingual engineering PDF report.",
        }
    },
)
async def generate_pdf_report_endpoint(
    payload: PDFReportRequest,
    request: Request,
) -> Response:
    """Produce a printable 1-2 page bilingual engineering PDF report (`application/pdf`)."""
    settings = cast(Settings, request.app.state.settings)
    pdf_bytes = await run_in_threadpool(_render_pdf_sync, payload, settings)
    safe_site = re.sub(r"[^A-Za-z0-9_.-]+", "_", payload.site_id).strip("_") or "SITE"
    filename = f"stratascan_{safe_site}_report.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/api/v1/interop/export-picks", tags=["interop"])
async def export_picks_interop_endpoint(payload: ExportPicksRequest) -> Response:
    """Export picks to PyGIMLi/Refrapy `.sgt` or SeisImager/Pickwin tabular text."""
    if payload.format == "seisimager":
        first = payload.shots[0]
        text = await run_in_threadpool(
            export_seisimager_picks,
            first.shot_x_m,
            first.receiver_x_m,
            [(t / 1000.0) if t is not None else None for t in first.pick_times_ms],
        )
        return Response(
            content=text.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="stratascan_seisimager.txt"'},
        )

    records = [
        ShotPickRecord(
            shot_x_m=s.shot_x_m,
            shot_y_m=s.shot_y_m,
            receiver_x_m=tuple(s.receiver_x_m),
            receiver_y_m=tuple(s.receiver_y_m) if s.receiver_y_m is not None else None,
            pick_times_s=tuple((t / 1000.0) if t is not None else None for t in s.pick_times_ms),
        )
        for s in payload.shots
    ]
    sgt_text = await run_in_threadpool(export_sgt_picks, records)
    return Response(
        content=sgt_text.encode("utf-8"),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="stratascan_picks.sgt"'},
    )


@router.post(
    "/api/v1/interop/import-vs-profile",
    response_model=ExternalVsImportResponse,
    tags=["interop"],
)
async def import_external_vs_profile_endpoint(
    payload: ExternalVsImportRequest,
) -> ExternalVsImportResponse:
    """Parse external Geopsy/MASW/borehole `Vs(z)` profile and produce TBDY 2018 report."""
    parsed = parse_external_vs_profile(payload.profile_text, source_label=payload.source_label)
    vs30_res = compute_vs30(
        list(parsed.layers),
        is_measured_vs=payload.is_measured_vs,
        is_empirical_estimate=payload.is_empirical_estimate,
    )
    report = build_tbdy2018_report(
        vs30_res,
        n60_30=payload.n60_30,
        cu_30_kpa=payload.cu_30_kpa,
        special_conditions=payload.special_conditions,
        site_id=payload.site_id,
    )
    return ExternalVsImportResponse(
        detected_format=parsed.detected_format,
        n_layers=len(parsed.layers),
        layers=[
            VsLayerInput(thickness_m=ly.thickness_m, vs_m_s=ly.vs_m_s) for ly in parsed.layers
        ],
        warnings=list(parsed.warnings),
        report=report,
        markdown_summary=_render_markdown_report(report),
    )


@router.post(
    "/api/v1/model/survey-line",
    response_model=SurveyLineResponse,
    tags=["modeling"],
)
async def model_survey_line_endpoint(payload: SurveyLineRequest) -> SurveyLineResponse:
    """Run multi-shot reciprocal time QC (`t_AB ≈ t_BA`) and optional Hagedoorn Plus-Minus."""
    line_shots = [
        LineShot(
            shot_id=s.shot_id,
            shot_x_m=s.shot_x_m,
            receiver_x_m=np.asarray(s.receiver_x_m, dtype=np.float64),
            pick_times_s=np.asarray(
                [(t / 1000.0) if t is not None else float("nan") for t in s.pick_times_ms],
                dtype=np.float64,
            ),
        )
        for s in payload.shots
    ]
    rec_pairs = await run_in_threadpool(
        check_reciprocal_times,
        line_shots,
        tolerance_ms=payload.reciprocal_tolerance_ms,
    )
    pm_schema: PlusMinusResponseSchema | None = None
    warns: list[str] = []

    if payload.run_plus_minus:
        sorted_shots = sorted(line_shots, key=lambda s: s.shot_x_m)
        # Prefer widest mutually-covering shot pair (handles roll-along & far off-end shots)
        best_pair: tuple[LineShot, LineShot] = (sorted_shots[0], sorted_shots[-1])
        best_span = -1.0
        for i_s in range(len(sorted_shots)):
            for j_s in range(i_s + 1, len(sorted_shots)):
                sa, sb = sorted_shots[i_s], sorted_shots[j_s]
                if (
                    float(np.min(sa.receiver_x_m)) - 6.0
                    <= sb.shot_x_m
                    <= float(np.max(sa.receiver_x_m)) + 6.0
                ) and (
                    float(np.min(sb.receiver_x_m)) - 6.0
                    <= sa.shot_x_m
                    <= float(np.max(sb.receiver_x_m)) + 6.0
                ):
                    span = abs(sb.shot_x_m - sa.shot_x_m)
                    if span > best_span:
                        best_span = span
                        best_pair = (sa, sb)
        try:
            pm = await run_in_threadpool(
                invert_plus_minus,
                best_pair[0],
                best_pair[1],
                wave_type=payload.wave_type,
                v1_m_s=payload.v1_m_s,
            )
            pm_schema = PlusMinusResponseSchema(
                wave_type=pm.wave_type,
                forward_shot_id=pm.forward_shot_id,
                reverse_shot_id=pm.reverse_shot_id,
                v1_m_s=pm.v1_m_s,
                v2_true_m_s=pm.v2_true_m_s,
                v2_apparent_fwd_m_s=pm.v2_apparent_fwd_m_s,
                v2_apparent_rev_m_s=pm.v2_apparent_rev_m_s,
                estimated_dip_deg=pm.estimated_dip_deg,
                reciprocal_time_ms=pm.reciprocal_time_ms,
                reciprocal_diff_ms=pm.reciprocal_diff_ms,
                geophone_x_m=[round(float(x), 3) for x in pm.geophone_x_m],
                depth_profile_m=[round(float(z), 3) for z in pm.depth_profile_m],
                warnings=list(pm.warnings),
            )
            warns.extend(pm.warnings)
        except ValueError as exc:
            warns.append(f"Plus-Minus inversion skipped: {exc}")

    return SurveyLineResponse(
        n_shots=len(line_shots),
        reciprocal_checks=[
            ReciprocalPairSchema(
                shot_a_id=p.shot_a_id,
                shot_b_id=p.shot_b_id,
                shot_a_x_m=p.shot_a_x_m,
                shot_b_x_m=p.shot_b_x_m,
                t_ab_ms=round(p.t_ab_ms, 3),
                t_ba_ms=round(p.t_ba_ms, 3),
                diff_ms=round(p.diff_ms, 3),
                passed=p.passed,
            )
            for p in rec_pairs
        ],
        plus_minus=pm_schema,
        warnings=warns,
    )
