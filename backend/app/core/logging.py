"""Structured JSON logging with a per-request context."""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, TextIO

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

_RESERVED = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "taskName",
}

_SENSITIVE_MARKERS = ("api_key", "apikey", "token", "password", "secret", "authorization")


def _sanitize(key: str, value: Any) -> Any:
    lowered = key.lower()
    if any(marker in lowered for marker in _SENSITIVE_MARKERS):
        return "<redacted>"
    if isinstance(value, str) and value.startswith("sk-") and len(value) > 8:
        return "<redacted>"
    return value


class JsonFormatter(logging.Formatter):
    """Render a log record as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", record.getMessage()),
        }
        rid = getattr(record, "request_id", None) or request_id_var.get()
        if rid:
            payload["request_id"] = rid
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            for key, value in fields.items():
                payload[key] = _sanitize(str(key), value)
        for key, value in record.__dict__.items():
            if key in _RESERVED or key in {"event", "fields", "request_id"}:
                continue
            if key.startswith("_"):
                continue
            payload[key] = _sanitize(key, value)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        try:
            return json.dumps(payload, ensure_ascii=False, default=str)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            payload["fields"] = str(fields)
            return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str | None = None, stream: TextIO | None = None) -> None:
    from app.core.config import settings

    root = logging.getLogger()
    root.setLevel((level or settings.log_level).upper())
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)


def get_logger(name: str = "app") -> logging.Logger:
    return logging.getLogger(name)


def set_request_id(request_id: str | None) -> Any:
    return request_id_var.set(request_id)


def reset_request_id(token: Any) -> None:
    request_id_var.reset(token)


def get_request_id() -> str | None:
    return request_id_var.get()


def log_event(event: str, level: int = logging.INFO, **fields: Any) -> None:
    get_logger("app").log(level, event, extra={"event": event, "fields": fields})


def hash_for_log(value: str) -> str:
    """Short, non-reversible identifier safe for logs."""
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
