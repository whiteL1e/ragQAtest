"""Small repository layer over SQLAlchemy models."""

from __future__ import annotations

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.db.models import ChatSession, Chunk, Document, Message, utcnow


class DocumentRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, **values: object) -> Document:
        doc = Document(**values)
        self.session.add(doc)
        self.session.flush()
        return doc

    def get(self, doc_id: str) -> Document | None:
        return self.session.get(Document, doc_id)

    def get_by_sha(self, sha256: str) -> Document | None:
        return self.session.scalar(select(Document).where(Document.sha256 == sha256))

    def list(self) -> list[Document]:
        return list(self.session.scalars(select(Document).order_by(Document.created_at.desc())))

    def update(self, doc: Document, **values: object) -> Document:
        for key, value in values.items():
            setattr(doc, key, value)
        doc.updated_at = utcnow()
        self.session.flush()
        return doc

    def delete(self, doc: Document) -> None:
        self.session.delete(doc)
        self.session.flush()

    def count(self) -> int:
        return int(self.session.scalar(select(func.count()).select_from(Document)) or 0)


class ChunkRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def add_many(self, chunks: list[Chunk]) -> None:
        self.session.add_all(chunks)
        self.session.flush()

    def get(self, chunk_id: str) -> Chunk | None:
        return self.session.get(Chunk, chunk_id)

    def list_by_doc(self, doc_id: str) -> list[Chunk]:
        return list(
            self.session.scalars(
                select(Chunk).where(Chunk.doc_id == doc_id).order_by(Chunk.chunk_index)
            )
        )

    def list_all(self) -> list[Chunk]:
        return list(self.session.scalars(select(Chunk).order_by(Chunk.doc_id, Chunk.chunk_index)))

    def count(self) -> int:
        return int(self.session.scalar(select(func.count()).select_from(Chunk)) or 0)

    def count_by_doc(self, doc_id: str) -> int:
        return int(
            self.session.scalar(
                select(func.count()).select_from(Chunk).where(Chunk.doc_id == doc_id)
            )
            or 0
        )

    def delete_by_doc(self, doc_id: str) -> int:
        result = self.session.execute(delete(Chunk).where(Chunk.doc_id == doc_id))
        return int(result.rowcount or 0)


class SessionRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, title: str = "新会话") -> ChatSession:
        chat = ChatSession(title=title)
        self.session.add(chat)
        self.session.flush()
        return chat

    def get(self, session_id: str) -> ChatSession | None:
        return self.session.get(ChatSession, session_id)

    def list(self) -> list[ChatSession]:
        return list(
            self.session.scalars(select(ChatSession).order_by(ChatSession.updated_at.desc()))
        )

    def rename(self, chat: ChatSession, title: str) -> ChatSession:
        chat.title = title
        chat.updated_at = utcnow()
        self.session.flush()
        return chat

    def touch(self, chat: ChatSession) -> None:
        chat.updated_at = utcnow()
        self.session.flush()

    def delete(self, chat: ChatSession) -> None:
        self.session.delete(chat)
        self.session.flush()


class MessageRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def add(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        citations_json: str | None = None,
        retrieval_json: str | None = None,
    ) -> Message:
        message = Message(
            session_id=session_id,
            role=role,
            content=content,
            citations_json=citations_json,
            retrieval_json=retrieval_json,
        )
        self.session.add(message)
        self.session.flush()
        return message

    def list_by_session(self, session_id: str, limit: int | None = None) -> list[Message]:
        if limit == 0:
            return []
        if limit is not None:
            stmt = (
                select(Message)
                .where(Message.session_id == session_id)
                .order_by(Message.created_at.desc(), Message.id.desc())
                .limit(limit)
            )
            return list(reversed(list(self.session.scalars(stmt))))
        stmt = (
            select(Message)
            .where(Message.session_id == session_id)
            .order_by(Message.created_at.asc(), Message.id.asc())
        )
        return list(self.session.scalars(stmt))

    def count_by_session(self, session_id: str) -> int:
        return int(
            self.session.scalar(
                select(func.count()).select_from(Message).where(Message.session_id == session_id)
            )
            or 0
        )

    def delete_by_session(self, session_id: str) -> int:
        result = self.session.execute(delete(Message).where(Message.session_id == session_id))
        return int(result.rowcount or 0)
