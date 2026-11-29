import time

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.db.database import build_engine
from app.db.models import Base, Chunk, Document
from app.db.repositories import (
    ChunkRepository,
    DocumentRepository,
    MessageRepository,
    SessionRepository,
)


@pytest.fixture
def session(tmp_path):
    engine = build_engine(str(tmp_path / "repo.db"))
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        yield db


def make_doc(session, sha="a" * 64, doc_id="doc-1") -> Document:
    doc = Document(
        id=doc_id,
        filename="sample.md",
        file_type="md",
        source_path="sample.md",
        sha256=sha,
        size_bytes=10,
        chunk_count=0,
        status="indexed",
    )
    session.add(doc)
    session.commit()
    return doc


def test_cascade_delete(session):
    on_delete_calls = []
    doc = make_doc(session)
    chunks = ChunkRepository(session)
    chunks.add_many(
        [
            Chunk(
                id=f"c{i}",
                doc_id=doc.id,
                chunk_index=i,
                text=f"text {i}",
                content_hash=f"h{i}",
                source_file="sample.md",
                char_start=0,
                char_end=5,
            )
            for i in range(2)
        ]
    )
    session.commit()
    assert chunks.count() == 2
    DocumentRepository(session).delete(doc)
    session.commit()
    assert chunks.count() == 0
    assert on_delete_calls == []


def test_duplicate_sha_raises(session):
    make_doc(session)
    session.add(
        Document(
            id="doc-2",
            filename="other.md",
            file_type="md",
            source_path="other.md",
            sha256="a" * 64,
            size_bytes=1,
            chunk_count=0,
            status="indexed",
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()


def test_message_order_and_cascade(session):
    sessions = SessionRepository(session)
    chat = sessions.create()
    session.commit()
    messages = MessageRepository(session)
    first = messages.add(chat.id, "user", "one")
    session.commit()
    time.sleep(0.01)
    second = messages.add(chat.id, "assistant", "two")
    session.commit()
    time.sleep(0.01)
    third = messages.add(chat.id, "user", "three")
    session.commit()
    listed = messages.list_by_session(chat.id)
    assert [m.content for m in listed] == ["one", "two", "three"]
    assert [m.id for m in listed] == [first.id, second.id, third.id]
    sessions.delete(chat)
    session.commit()
    assert messages.count_by_session(chat.id) == 0
