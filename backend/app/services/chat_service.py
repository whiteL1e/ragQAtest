"""Chat orchestration: persist history, retrieve, stream and save citations."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.core.exceptions import AppError, NotFoundError
from app.core.logging import get_request_id, log_event
from app.db.repositories import SessionRepository
from app.rag.context_builder import build_context
from app.rag.generator import GroundedGenerator
from app.rag.retriever import Retriever
from app.services.session_service import SessionService


class ChatService:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        retriever: Retriever,
        generator: GroundedGenerator,
        sessions: SessionService | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.retriever = retriever
        self.generator = generator
        self.sessions = sessions or SessionService(session_factory)

    def ensure_session(self, session_id: str) -> None:
        with self.session_factory() as session:
            if SessionRepository(session).get(session_id) is None:
                raise NotFoundError(f"Session not found: {session_id}")

    async def stream_chat(
        self, session_id: str, message: str, top_k: int | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        self.ensure_session(session_id)
        history = self.sessions.get_history(session_id)
        user_message = self.sessions.add_message(session_id, "user", message)
        result = None
        try:
            result = await self.retriever.retrieve(message, history, top_k)
            bundle = build_context(result.selected, result.candidates)
            yield {
                "event": "meta",
                "data": {
                    "session_id": session_id,
                    "message_id": user_message.id,
                    "rewritten_query": result.rewritten_query,
                    "query_type": result.query_type,
                },
            }
            yield {
                "event": "retrieval",
                "data": {
                    "candidates": len(result.candidates),
                    "selected": [
                        {
                            "index": item.index,
                            "chunk_id": item.chunk_id,
                            "source_file": item.source_file,
                            "page_label": item.page_label,
                            "score": item.score,
                        }
                        for item in bundle.items
                    ],
                },
            }

            async for generation in self.generator.generate(message, result, bundle, history):
                if generation.type == "delta":
                    yield {"event": "delta", "data": {"text": generation.text}}
                elif generation.type == "done" and generation.answer is not None:
                    answer = generation.answer
                    citations = [citation.to_dict() for citation in answer.citations]
                    timings = dict(result.timings_ms)
                    timings.update(answer.timings)
                    saved = self.sessions.add_message(
                        session_id,
                        "assistant",
                        answer.text,
                        citations=citations,
                        retrieval={
                            "query_type": result.query_type,
                            "rewritten_query": result.rewritten_query,
                            "candidates": len(result.candidates),
                            "mode": answer.mode,
                        },
                    )
                    yield {
                        "event": "done",
                        "data": {
                            "message_id": saved.id,
                            "citations": citations,
                            "refused": answer.refused,
                            "final_text": answer.text,
                            "mode": answer.mode,
                            "timings_ms": timings,
                        },
                    }
        except Exception as exc:
            code = exc.code if isinstance(exc, AppError) else "INTERNAL"
            log_event("chat_stream_error", code=code, error=str(exc))
            self.sessions.add_message(
                session_id,
                "assistant",
                "",
                citations=[],
                retrieval={"error": code},
            )
            yield {
                "event": "error",
                "data": {
                    "code": code,
                    "message": str(exc) if isinstance(exc, AppError) else "Internal server error",
                    "request_id": get_request_id(),
                },
            }
