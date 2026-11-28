"""Session and message persistence with multi-turn history."""

from __future__ import annotations

import json

from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.core.exceptions import NotFoundError
from app.db.models import ChatSession, Message
from app.db.repositories import MessageRepository, SessionRepository


class SessionService:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self.session_factory = session_factory

    def create(self, title: str | None = None) -> ChatSession:
        with self.session_factory() as session:
            chat = SessionRepository(session).create(title or "新会话")
            session.commit()
            session.refresh(chat)
            session.expunge(chat)
            return chat

    def list(self) -> list[ChatSession]:
        with self.session_factory() as session:
            chats = SessionRepository(session).list()
            for chat in chats:
                session.expunge(chat)
            return chats

    def get(self, session_id: str) -> ChatSession:
        with self.session_factory() as session:
            chat = SessionRepository(session).get(session_id)
            if chat is None:
                raise NotFoundError(f"Session not found: {session_id}")
            session.expunge(chat)
            return chat

    def rename(self, session_id: str, title: str) -> ChatSession:
        with self.session_factory() as session:
            repo = SessionRepository(session)
            chat = repo.get(session_id)
            if chat is None:
                raise NotFoundError(f"Session not found: {session_id}")
            repo.rename(chat, title)
            session.commit()
            session.refresh(chat)
            session.expunge(chat)
            return chat

    def delete(self, session_id: str) -> None:
        with self.session_factory() as session:
            repo = SessionRepository(session)
            chat = repo.get(session_id)
            if chat is None:
                raise NotFoundError(f"Session not found: {session_id}")
            repo.delete(chat)
            session.commit()

    def messages(self, session_id: str) -> list[Message]:
        with self.session_factory() as session:
            if SessionRepository(session).get(session_id) is None:
                raise NotFoundError(f"Session not found: {session_id}")
            messages = MessageRepository(session).list_by_session(session_id)
            for message in messages:
                session.expunge(message)
            return messages

    def get_history(self, session_id: str, max_turns: int | None = None) -> list[dict[str, str]]:
        turns = max_turns or settings.history_max_turns
        messages = self.messages(session_id)
        return [
            {"role": message.role, "content": message.content} for message in messages[-turns * 2 :]
        ]

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        citations: list[dict] | None = None,
        retrieval: dict | None = None,
    ) -> Message:
        with self.session_factory() as session:
            session_repo = SessionRepository(session)
            chat = session_repo.get(session_id)
            if chat is None:
                raise NotFoundError(f"Session not found: {session_id}")
            message_repo = MessageRepository(session)
            if role == "user" and message_repo.count_by_session(session_id) == 0:
                session_repo.rename(chat, content.strip()[:30] or "新会话")
            message = message_repo.add(
                session_id,
                role,
                content,
                citations_json=json.dumps(citations, ensure_ascii=False)
                if citations is not None
                else None,
                retrieval_json=json.dumps(retrieval, ensure_ascii=False)
                if retrieval is not None
                else None,
            )
            session.commit()
            session.refresh(message)
            session.expunge(message)
            return message
