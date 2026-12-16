"""Unit tests for StrataScanAPIClient HTTP transport and error mapping."""

from __future__ import annotations

import json

import httpx
import pytest

from stratascan.ui.client import APIConnectionError, APIRequestError, StrataScanAPIClient


def test_api_client_success_endpoints_and_picker_mode() -> None:
    """Verify StrataScanAPIClient serializes JSON/multipart requests and returns parsed outputs."""
    captured: list[tuple[str, str, bytes]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append((request.method, request.url.path, request.content))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "model_loaded": True})
        if request.url.path == "/api/v1/pick":
            return httpx.Response(200, json={"source_name": "ok.sgy", "picks": []})
        if request.url.path == "/api/v1/spectrum":
            return httpx.Response(200, json={"source_name": "ok.sgy", "n_traces_used": 8})
        if request.url.path == "/api/v1/model":
            return httpx.Response(200, json={"wave_type": "SH", "layers": []})
        if request.url.path == "/api/v1/report":
            return httpx.Response(200, json={"report": {}, "markdown_summary": "# ok"})
        if request.url.path == "/api/v1/report/pdf":
            return httpx.Response(200, content=b"%PDF-1.4\n%%EOF")
        if request.url.path == "/api/v1/interop/export-picks":
            return httpx.Response(200, text="2 # shot/geophone points\n0.0 0.0\n")
        if request.url.path == "/api/v1/interop/import-vs-profile":
            return httpx.Response(200, json={"detected_format": "csv", "report": {"vs30_m_s": 380}})
        if request.url.path == "/api/v1/pick/sh-polarity":
            return httpx.Response(200, json={"source_name": "sh_stack", "n_traces": 12})
        if request.url.path == "/api/v1/model/survey-line":
            return httpx.Response(200, json={"reciprocal_checks": [], "plus_minus": None})
        return httpx.Response(404, json={"message": "not found", "error_code": "not_found"})

    client = StrataScanAPIClient(
        base_url="http://testserver:8000/",
        transport=httpx.MockTransport(_handler),
    )
    assert client.base_url == "http://testserver:8000"
    assert client.health()["model_loaded"] is True

    pick_out = client.pick({"source": "sample", "picker_mode": "aic_physics"})
    assert pick_out["source_name"] == "ok.sgy"
    assert json.loads(captured[-1][2].decode("utf-8"))["picker_mode"] == "aic_physics"

    pick_mp = client.pick(
        {"wave_type": "SH"},
        upload_bytes=b"SEGY_DATA",
        upload_filename="line1.sgy",
    )
    assert pick_mp["source_name"] == "ok.sgy"
    assert b"line1.sgy" in captured[-1][2]

    spec_out = client.spectrum({"source": "sample", "trace_index": 0})
    assert spec_out["n_traces_used"] == 8
    spec_mp = client.spectrum(
        {"trace_index": 0},
        upload_bytes=b"SEG2_DATA",
        upload_filename="line1.dat",
    )
    assert spec_mp["n_traces_used"] == 8

    assert client.model({"wave_type": "SH"})["wave_type"] == "SH"
    assert client.report({"vs30_m_s": 350.0})["markdown_summary"] == "# ok"
    assert client.report_pdf({"site_id": "S1"}).startswith(b"%PDF-")
    assert "shot/geophone" in client.export_picks({"format": "sgt", "shots": []})
    assert client.import_vs_profile({"profile_text": "5,200"})["detected_format"] == "csv"
    pol = client.pick_sh_polarity(
        pos_bytes=b"POS",
        pos_filename="p.sg2",
        neg_bytes=b"NEG",
        neg_filename="n.sg2",
    )
    assert pol["n_traces"] == 12
    assert client.survey_line({"shots": []})["reciprocal_checks"] == []


def test_api_client_error_mapping() -> None:
    """Verify HTTP 4xx/5xx -> APIRequestError and httpx.RequestError -> APIConnectionError."""

    def _err_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/pick":
            return httpx.Response(
                422,
                json={"error_code": "validation_error", "message": "Invalid field"},
            )
        if request.url.path == "/api/v1/report/pdf":
            return httpx.Response(503, text="Model missing")
        raise httpx.ConnectError("connection refused", request=request)

    client = StrataScanAPIClient(
        base_url="http://127.0.0.1:8000",
        transport=httpx.MockTransport(_err_handler),
    )

    with pytest.raises(APIRequestError) as exc_req:
        client.pick({"source": "sample"})
    assert exc_req.value.status_code == 422
    assert exc_req.value.error_code == "validation_error"

    with pytest.raises(APIRequestError) as exc_pdf:
        client.report_pdf({"site_id": "S1"})
    assert exc_pdf.value.status_code == 503

    with pytest.raises(APIConnectionError):
        client.health()

    with pytest.raises(APIConnectionError):
        client.spectrum({"source": "sample"})

    with pytest.raises(APIConnectionError):
        client.model({"wave_type": "P"})

    with pytest.raises(APIConnectionError):
        client.report({"vs30_m_s": 300.0})
    with pytest.raises(APIConnectionError):
        client.export_picks({"format": "sgt", "shots": []})
    with pytest.raises(APIConnectionError):
        client.import_vs_profile({"profile_text": "5,200"})
    with pytest.raises(APIConnectionError):
        client.pick_sh_polarity(
            pos_bytes=b"P", pos_filename="p.sg2", neg_bytes=b"N", neg_filename="n.sg2"
        )
    with pytest.raises(APIConnectionError):
        client.survey_line({"shots": []})

    with pytest.raises(APIConnectionError):
        StrataScanAPIClient(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(
                lambda r: (_ for _ in ()).throw(httpx.ConnectError("down", request=r))
            ),
        ).report_pdf({"site_id": "S1"})
