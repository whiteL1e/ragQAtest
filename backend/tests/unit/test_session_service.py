import pytest
from sqlalchemy.orm import sessionmaker

from app.core.exceptions import NotFoundError
from app.db.database import build_engine
from app.db.models import Base
from app.db.repositories import MessageRepository
from app.services.session_service import SessionService


@pytest.fixture
def sessions(tmp_path):
    engine = build_engine(str(tmp_path / "sessions.db"))
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    return SessionService(factory), factory


def test_title_from_first_user_message(sessions):
    service, _ = sessions
    chat = service.create()
    question = "这是一条很长很长的第一条用户问题，用来验证标题截断行为。"
    service.add_message(chat.id, "user", question)
    updated = service.get(chat.id)
    assert updated.title == question[:30]
    assert len(updated.title) <= 30


def test_history_returns_last_turns(sessions):
    service, _ = sessions
    chat = service.create()
    for index in range(5):
        service.add_message(chat.id, "user", f"问题{index}")
        service.add_message(chat.id, "assistant", f"回答{index}")
    history = service.get_history(chat.id, max_turns=2)
    assert len(history) == 4
    assert history[-1]["content"] == "回答4"


def test_cascade_delete_messages(sessions):
    service, factory = sessions
    chat = service.create()
    service.add_message(chat.id, "user", "你好")
    service.add_message(chat.id, "assistant", "你好")
    with factory() as session:
        assert MessageRepository(session).count_by_session(chat.id) == 2
    service.delete(chat.id)
    with factory() as session:
        assert MessageRepository(session).count_by_session(chat.id) == 0


def test_unknown_session_raises(sessions):
    service, _ = sessions
    with pytest.raises(NotFoundError):
        service.get("missing")
    with pytest.raises(NotFoundError):
        service.add_message("missing", "user", "hi")


def test_rename(sessions):
    service, _ = sessions
    chat = service.create()
    renamed = service.rename(chat.id, "新标题")
    assert renamed.title == "新标题"
