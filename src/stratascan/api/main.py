"""FastAPI application factory, structlog request middleware, and centralized error handlers."""

from __future__ import annotations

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


def _request_id_of(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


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
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )
    application.add_middleware(GZipMiddleware, minimum_size=1024)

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
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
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
            message=str(exc),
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
            message=str(exc),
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
            message=str(exc),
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
            message=str(exc),
            request_id=_request_id_of(request),
        )
        return JSONResponse(status_code=400, content=payload.model_dump())

    @application.exception_handler(FileNotFoundError)
    async def handle_file_not_found(
        request: Request,
        exc: FileNotFoundError,
    ) -> JSONResponse:
        payload = ErrorResponse(
            error_code="not_found",
            message=str(exc),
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
    return application


app = create_app()
