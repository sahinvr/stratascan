"""FastAPI application factory, structlog request middleware, and centralized error handlers."""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from stratascan import __version__
from stratascan.api.routes import router
from stratascan.api.schemas import ErrorResponse
from stratascan.config import Settings, get_settings
from stratascan.io.reader import SeismicIOError, SeismicValidationError, UnsupportedFormatError
from stratascan.logging import configure_logging, get_logger
from stratascan.picking.ml_picker import (
    LightGBMFirstBreakPicker,
    MLPickerConfig,
    resolve_model_path,
)

logger = get_logger(__name__)


_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _request_id_of(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def _sanitize_error_message(raw: str) -> str:
    """Redact host filesystem paths before returning error text in HTTP responses."""
    return re.sub(r"(/[^ \n\r\t'\"]+|[A-Za-z]:\\[^ \n\r\t'\"]+)", "<path>", raw)


class _PayloadTooLargeError(Exception):
    """Internal signal raised when streamed HTTP request body exceeds limit."""


class MaxBodySizeMiddleware:
    """Pure ASGI middleware bounding Content-Length and streamed request bytes before parsing."""

    def __init__(self, app: ASGIApp, *, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        raw_cl = headers.get(b"content-length")
        if raw_cl is not None:
            try:
                content_length = int(raw_cl.decode("ascii"))
            except ValueError:
                content_length = -1
            if content_length > self.max_body_bytes:
                resp = JSONResponse(
                    status_code=413,
                    content=ErrorResponse(
                        error_code="payload_too_large",
                        message="Request body exceeds maximum allowed size.",
                    ).model_dump(),
                )
                await resp(scope, receive, send)
                return

        received_bytes = 0

        async def bounded_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > self.max_body_bytes:
                    raise _PayloadTooLargeError()
            return message

        response_started = False

        async def checked_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, bounded_receive, checked_send)
        except _PayloadTooLargeError:
            if not response_started:
                resp = JSONResponse(
                    status_code=413,
                    content=ErrorResponse(
                        error_code="payload_too_large",
                        message="Request body exceeds maximum allowed size.",
                    ).model_dump(),
                )
                await resp(scope, receive, send)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the decoupled StrataScan FastAPI application."""
    cfg = settings if settings is not None else get_settings()
    configure_logging(level=cfg.log_level, log_format=cfg.log_format)

    application = FastAPI(
        title="StrataScan API",
        version=__version__,
        description=(
            "Near-surface seismic first-break picking, spectral diagnostics, "
            "layered velocity modeling, Vs30, and deterministic TBDY 2018 reporting API."
        ),
    )
    application.state.settings = cfg

    # Preload lightweight P & SH LightGBM picker artifacts via multi-tier path resolver
    ml_pickers: dict[str, LightGBMFirstBreakPicker] = {}
    p_model_name: str | None = None
    wave_types: tuple[Literal["P", "SH"], ...] = ("P", "SH")
    for wt in wave_types:
        resolved_model = resolve_model_path(models_dir=cfg.models_dir, wave_type=wt)
        if resolved_model.is_file():
            ml_pickers[wt] = LightGBMFirstBreakPicker(
                MLPickerConfig(model_path=resolved_model, wave_type=wt)
            )
            if wt == "P":
                p_model_name = resolved_model.name
    application.state.ml_pickers = ml_pickers
    application.state.ml_picker = ml_pickers.get("P")
    application.state.model_name = p_model_name

    @application.middleware("http")
    async def request_logging_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        raw_req_id = request.headers.get("X-Request-ID", "").strip()
        req_id = raw_req_id if _REQUEST_ID_RE.fullmatch(raw_req_id) else uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        start = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception as exc:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.exception(
                "http_request_unhandled_error",
                request_id=req_id,
                method=request.method,
                path=request.url.path,
                duration_ms=duration_ms,
                error_type=type(exc).__name__,
            )
            payload = ErrorResponse(
                error_code="internal_server_error",
                message="An unexpected internal server error occurred.",
                request_id=req_id,
            )
            return JSONResponse(
                status_code=500,
                content=payload.model_dump(),
                headers={"X-Request-ID": req_id},
            )

        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "http_request_completed",
            request_id=req_id,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
        )
        return response

    @application.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        payload = ErrorResponse(
            error_code="validation_error",
            message="Request payload failed schema validation.",
            details=jsonable_encoder(exc.errors()),
            request_id=_request_id_of(request),
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @application.exception_handler(ValidationError)
    async def handle_pydantic_validation_error(
        request: Request,
        exc: ValidationError,
    ) -> JSONResponse:
        payload = ErrorResponse(
            error_code="validation_error",
            message="Input failed Pydantic schema validation.",
            details=jsonable_encoder(exc.errors()),
            request_id=_request_id_of(request),
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @application.exception_handler(UnsupportedFormatError)
    async def handle_unsupported_format(
        request: Request,
        exc: UnsupportedFormatError,
    ) -> JSONResponse:
        payload = ErrorResponse(
            error_code="unsupported_format",
            message=_sanitize_error_message(str(exc)),
            request_id=_request_id_of(request),
        )
        return JSONResponse(status_code=400, content=payload.model_dump())

    @application.exception_handler(SeismicValidationError)
    async def handle_seismic_validation_error(
        request: Request,
        exc: SeismicValidationError,
    ) -> JSONResponse:
        payload = ErrorResponse(
            error_code="seismic_validation_error",
            message=_sanitize_error_message(str(exc)),
            request_id=_request_id_of(request),
        )
        return JSONResponse(status_code=400, content=payload.model_dump())

    @application.exception_handler(SeismicIOError)
    async def handle_seismic_io_error(
        request: Request,
        exc: SeismicIOError,
    ) -> JSONResponse:
        payload = ErrorResponse(
            error_code="seismic_io_error",
            message=_sanitize_error_message(str(exc)),
            request_id=_request_id_of(request),
        )
        return JSONResponse(status_code=400, content=payload.model_dump())

    @application.exception_handler(ValueError)
    async def handle_value_error(
        request: Request,
        exc: ValueError,
    ) -> JSONResponse:
        payload = ErrorResponse(
            error_code="bad_request",
            message=_sanitize_error_message(str(exc)),
            request_id=_request_id_of(request),
        )
        return JSONResponse(status_code=400, content=payload.model_dump())

    @application.exception_handler(FileNotFoundError)
    async def handle_file_not_found(
        request: Request,
        exc: FileNotFoundError,
    ) -> JSONResponse:
        msg = _sanitize_error_message(str(exc))
        if "model" in msg.lower() or "font" in msg.lower():
            logger.error("server_asset_missing", request_id=_request_id_of(request), detail=msg)
            payload = ErrorResponse(
                error_code="service_unavailable",
                message="Required server artifact is unavailable.",
                request_id=_request_id_of(request),
            )
            return JSONResponse(status_code=503, content=payload.model_dump())
        payload = ErrorResponse(
            error_code="not_found",
            message=msg,
            request_id=_request_id_of(request),
        )
        return JSONResponse(status_code=404, content=payload.model_dump())

    @application.exception_handler(HTTPException)
    async def handle_http_exception(
        request: Request,
        exc: HTTPException,
    ) -> JSONResponse:
        code = "validation_error" if exc.status_code == 422 else f"http_{exc.status_code}"
        message = exc.detail if isinstance(exc.detail, str) else "Request error."
        details = None if isinstance(exc.detail, str) else exc.detail
        payload = ErrorResponse(
            error_code=code,
            message=message,
            details=details,
            request_id=_request_id_of(request),
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @application.exception_handler(Exception)
    async def handle_unexpected_exception(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception(
            "api_unexpected_error",
            request_id=_request_id_of(request),
            error_type=type(exc).__name__,
        )
        payload = ErrorResponse(
            error_code="internal_server_error",
            message="An unexpected internal server error occurred.",
            request_id=_request_id_of(request),
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    application.include_router(router)

    # Register ASGI middleware bottom-up so CORSMiddleware stays outermost (wraps 413/500)
    # Allow 2x max_upload_mb for dual-shot SH +/- polarity uploads on /api/v1/pick/sh-polarity
    max_body_bytes = int(
        (max(cfg.max_upload_mb * 2.0, cfg.max_pdf_image_mb * 2.0) + 4.0) * 1024 * 1024
    )
    application.add_middleware(GZipMiddleware, minimum_size=1024)
    application.add_middleware(MaxBodySizeMiddleware, max_body_bytes=max_body_bytes)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )
    return application


app = create_app()
