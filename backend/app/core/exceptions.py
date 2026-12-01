"""Unified application errors and FastAPI exception handlers."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.logging import get_request_id, log_event


class AppError(Exception):
    code = "INTERNAL"
    status_code = 500

    def __init__(
        self,
        message: str | None = None,
        *,
        details: Any = None,
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        self.message = message or self.code
        self.details = details
        if code:
            self.code = code
        if status_code:
            self.status_code = status_code
        super().__init__(self.message)


class ValidationAppError(AppError):
    code = "VALIDATION_ERROR"
    status_code = 422


class NotFoundError(AppError):
    code = "NOT_FOUND"
    status_code = 404


class ConflictError(AppError):
    code = "CONFLICT"
    status_code = 409


class UnsupportedFileError(AppError):
    code = "UNSUPPORTED_FILE"
    status_code = 415


class DocParseError(AppError):
    code = "DOC_PARSE_ERROR"
    status_code = 422


class IndexErrorApp(AppError):
    code = "INDEX_ERROR"
    status_code = 500


class LLMError(AppError):
    code = "LLM_ERROR"
    status_code = 502


class RetrievalError(AppError):
    code = "RETRIEVAL_ERROR"
    status_code = 500


class LLMUnavailable(Exception):
    """Raised when the LLM is disabled or not configured."""


def error_body(exc: AppError) -> dict[str, Any]:
    return {
        "error": {
            "code": exc.code,
            "message": exc.message,
            "details": exc.details,
            "request_id": get_request_id(),
        }
    }


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        log_event("application_error", code=exc.code, message=exc.message)
        return JSONResponse(status_code=exc.status_code, content=error_body(exc))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        err = ValidationAppError("Request validation failed", details=exc.errors())
        log_event("validation_error", details=str(exc.errors()))
        return JSONResponse(status_code=422, content=error_body(err))

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        import logging

        logging.getLogger("app").exception("unhandled_exception", exc_info=exc)
        err = AppError("Internal server error")
        return JSONResponse(status_code=500, content=error_body(err))
