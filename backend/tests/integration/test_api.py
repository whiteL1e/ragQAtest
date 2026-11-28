import json

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def client(make_container):
    container = make_container()
    app = create_app(container)
    with TestClient(app) as test_client:
        yield test_client, container


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    event_name = ""
    for line in text.splitlines():
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            events.append((event_name, json.loads(line[5:].strip())))
    return events


def test_health_ok(client):
    test_client, _ = client
    response = test_client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert set(body["checks"]) == {"db", "qdrant", "embedding", "reranker", "llm"}


def test_session_lifecycle(client):
    test_client, _ = client
    created = test_client.post("/api/sessions", json={})
    assert created.status_code == 201
    session_id = created.json()["id"]
    assert test_client.get("/api/sessions").json()[0]["id"] == session_id
    renamed = test_client.patch(f"/api/sessions/{session_id}", json={"title": "测试"})
    assert renamed.json()["title"] == "测试"
    assert test_client.delete(f"/api/sessions/{session_id}").json()["deleted"] is True
    assert test_client.get("/api/sessions").json() == []


def test_upload_list_and_delete(client, sample_files):
    test_client, container = client
    data = sample_files["md"].read_bytes()
    response = test_client.post(
        "/api/documents/upload",
        files={"file": ("sample.md", data, "text/markdown")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["report"]["status"] == "indexed"
    assert body["report"]["chunk_count"] > 0
    doc_id = body["report"]["doc_id"]

    listed = test_client.get("/api/documents").json()
    assert listed[0]["id"] == doc_id
    assert listed[0]["filename"] == "sample.md"

    duplicate = test_client.post(
        "/api/documents/upload",
        files={"file": ("sample.md", data, "text/markdown")},
    )
    assert duplicate.json()["report"]["status"] == "duplicate"

    assert test_client.delete(f"/api/documents/{doc_id}").json()["deleted"] is True
    assert test_client.get("/api/documents").json() == []
    assert container.store.count() == 0


def test_unsupported_upload_returns_415(client):
    test_client, _ = client
    response = test_client.post(
        "/api/documents/upload",
        files={"file": ("bad.exe", b"MZ", "application/octet-stream")},
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "UNSUPPORTED_FILE"


def test_chat_stream_events_and_citations(client, sample_files):
    test_client, _ = client
    data = sample_files["md"].read_bytes()
    test_client.post(
        "/api/documents/upload",
        files={"file": ("sample.md", data, "text/markdown")},
    )
    session_id = test_client.post("/api/sessions", json={}).json()["id"]
    with test_client.stream(
        "POST",
        "/api/chat/stream",
        json={"session_id": session_id, "message": "退款政策是什么"},
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        text = "".join(response.iter_text())

    events = parse_sse(text)
    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert "retrieval" in names
    assert "delta" in names
    assert names[-1] == "done"
    done = events[-1][1]
    assert done["refused"] is False
    assert done["citations"]
    assert "[1]" in done["final_text"]

    messages = test_client.get(f"/api/sessions/{session_id}/messages").json()
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[-1]["citations"]


def test_chat_unknown_session_returns_404(client):
    test_client, _ = client
    response = test_client.post(
        "/api/chat/stream",
        json={"session_id": "missing", "message": "你好"},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"
