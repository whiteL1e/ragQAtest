"""Session CRUD and message history."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends

from app.api.deps import get_container
from app.schemas.common import MessageOut, SessionCreate, SessionOut, SessionRename
from app.services.container import ServiceContainer

router = APIRouter(prefix="/sessions", tags=["sessions"])


def _session_out(chat) -> SessionOut:
    return SessionOut(
        id=chat.id,
        title=chat.title,
        created_at=chat.created_at,
        updated_at=chat.updated_at,
    )


@router.post("", response_model=SessionOut, status_code=201)
def create_session(
    payload: SessionCreate | None = None,
    container: ServiceContainer = Depends(get_container),
) -> SessionOut:
    chat = container.sessions.create(payload.title if payload else None)
    return _session_out(chat)


@router.get("", response_model=list[SessionOut])
def list_sessions(container: ServiceContainer = Depends(get_container)) -> list[SessionOut]:
    return [_session_out(chat) for chat in container.sessions.list()]


@router.patch("/{session_id}", response_model=SessionOut)
def rename_session(
    session_id: str,
    payload: SessionRename,
    container: ServiceContainer = Depends(get_container),
) -> SessionOut:
    return _session_out(container.sessions.rename(session_id, payload.title))


@router.delete("/{session_id}")
def delete_session(
    session_id: str, container: ServiceContainer = Depends(get_container)
) -> dict[str, bool]:
    container.sessions.delete(session_id)
    return {"deleted": True}


@router.get("/{session_id}/messages", response_model=list[MessageOut])
def list_messages(
    session_id: str, container: ServiceContainer = Depends(get_container)
) -> list[MessageOut]:
    output = []
    for message in container.sessions.messages(session_id):
        citations = json.loads(message.citations_json) if message.citations_json else []
        output.append(
            MessageOut(
                id=message.id,
                session_id=message.session_id,
                role=message.role,
                content=message.content,
                citations=citations,
                created_at=message.created_at,
            )
        )
    return output
