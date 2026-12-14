"""Thin synchronous httpx client connecting the Streamlit UI to the decoupled FastAPI backend."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"


class APIConnectionError(Exception):
    """Raised when the FastAPI server cannot be reached."""


class APIRequestError(Exception):
    """Raised when the FastAPI server returns a 4xx or 5xx error response."""

    def __init__(self, status_code: int, message: str, error_code: str = "api_error") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


class StrataScanAPIClient:
    """HTTP client for StrataScan FastAPI v1 endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_s: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved = base_url or os.environ.get("STRATASCAN_API_URL", DEFAULT_API_URL)
        self.base_url = resolved.rstrip("/")
        self.timeout_s = timeout_s
        self._transport = transport

    def _make_client(self) -> httpx.Client:
        if self._transport is not None:
            return httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout_s,
                transport=self._transport,
                trust_env=False,
            )
        return httpx.Client(base_url=self.base_url, timeout=self.timeout_s, trust_env=False)

    @staticmethod
    def _handle_response(response: httpx.Response) -> dict[str, Any]:
        if response.status_code >= 400:
            try:
                payload = response.json()
                message = str(payload.get("message") or payload.get("detail") or response.text)
                error_code = str(payload.get("error_code", f"http_{response.status_code}"))
            except Exception:
                message = response.text or f"HTTP {response.status_code}"
                error_code = f"http_{response.status_code}"
            raise APIRequestError(response.status_code, message, error_code=error_code)
        data: dict[str, Any] = response.json()
        return data

    def health(self) -> dict[str, Any]:
        """Call `GET /health` to verify backend and LightGBM readiness."""
        try:
            with self._make_client() as client:
                resp = client.get("/health")
            return self._handle_response(resp)
        except httpx.RequestError as exc:
            raise APIConnectionError(
                f"Cannot reach StrataScan API at {self.base_url}: {exc}"
            ) from exc

    def pick(
        self,
        payload: dict[str, Any],
        *,
        upload_bytes: bytes | None = None,
        upload_filename: str | None = None,
    ) -> dict[str, Any]:
        """Call `POST /api/v1/pick` via JSON or multipart SEG-2/SEG-Y upload."""
        try:
            with self._make_client() as client:
                if upload_bytes is not None and upload_filename:
                    resp = client.post(
                        "/api/v1/pick",
                        files={"file": (upload_filename, upload_bytes, "application/octet-stream")},
                        data={"options": json.dumps(payload)},
                    )
                else:
                    resp = client.post("/api/v1/pick", json=payload)
            return self._handle_response(resp)
        except httpx.RequestError as exc:
            raise APIConnectionError(
                f"Cannot reach StrataScan API at {self.base_url}: {exc}"
            ) from exc

    def spectrum(
        self,
        payload: dict[str, Any],
        *,
        upload_bytes: bytes | None = None,
        upload_filename: str | None = None,
    ) -> dict[str, Any]:
        """Call `POST /api/v1/spectrum` via JSON or multipart SEG-2/SEG-Y upload."""
        try:
            with self._make_client() as client:
                if upload_bytes is not None and upload_filename:
                    resp = client.post(
                        "/api/v1/spectrum",
                        files={"file": (upload_filename, upload_bytes, "application/octet-stream")},
                        data={"options": json.dumps(payload)},
                    )
                else:
                    resp = client.post("/api/v1/spectrum", json=payload)
            return self._handle_response(resp)
        except httpx.RequestError as exc:
            raise APIConnectionError(
                f"Cannot reach StrataScan API at {self.base_url}: {exc}"
            ) from exc

    def model(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Call `POST /api/v1/model` for 1-3 layer refraction inversion and Vs30."""
        try:
            with self._make_client() as client:
                resp = client.post("/api/v1/model", json=payload)
            return self._handle_response(resp)
        except httpx.RequestError as exc:
            raise APIConnectionError(
                f"Cannot reach StrataScan API at {self.base_url}: {exc}"
            ) from exc

    def report(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Call `POST /api/v1/report` for deterministic TBDY 2018 JSON + Markdown summary."""
        try:
            with self._make_client() as client:
                resp = client.post("/api/v1/report", json=payload)
            return self._handle_response(resp)
        except httpx.RequestError as exc:
            raise APIConnectionError(
                f"Cannot reach StrataScan API at {self.base_url}: {exc}"
            ) from exc

    def report_pdf(self, payload: dict[str, Any]) -> bytes:
        """Call `POST /api/v1/report/pdf` and return raw printable PDF bytes."""
        try:
            with self._make_client() as client:
                resp = client.post("/api/v1/report/pdf", json=payload)
            if resp.status_code >= 400:
                self._handle_response(resp)
            return bytes(resp.content)
        except httpx.RequestError as exc:
            raise APIConnectionError(
                f"Cannot reach StrataScan API at {self.base_url}: {exc}"
            ) from exc
