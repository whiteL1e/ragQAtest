"""SSE chat endpoint."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.api.deps import get_container
from app.schemas.common import ChatRequest
from app.services.container import ServiceContainer

router = APIRouter(prefix="/chat", tags=["chat"])


def sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


@router.post("/stream")
async def chat_stream(
    payload: ChatRequest, container: ServiceContainer = Depends(get_container)
) -> StreamingResponse:
    container.chats.ensure_session(payload.session_id)

    async def generate() -> AsyncIterator[str]:
        async for item in container.chats.stream_chat(
            payload.session_id, payload.message, payload.top_k
        ):
            yield sse_event(item["event"], item["data"])

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
