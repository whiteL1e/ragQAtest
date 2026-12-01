"""FastAPI dependencies resolving the service container."""

from __future__ import annotations

from fastapi import Request

from app.services.container import ServiceContainer


def get_container(request: Request) -> ServiceContainer:
    container = getattr(request.app.state, "services", None)
    if container is None:
        raise RuntimeError("Service container is not initialized")
    return container
