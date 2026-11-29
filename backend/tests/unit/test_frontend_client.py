import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "frontend"))

import api_client  # noqa: E402


class FakeResponse:
    status_code = 200

    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_lines(self):
        return iter(self.lines)


class FakeClient:
    lines: list[str] = []

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def stream(self, method, path, json=None):
        return FakeResponse(self.lines)


def test_stream_chat_parses_events(monkeypatch):
    FakeClient.lines = [
        "event: meta",
        'data: {"session_id": "s1", "message_id": "m1"}',
        "",
        "event: delta",
        'data: {"text": "你好"}',
        "",
        "event: done",
        'data: {"final_text": "你好 [1]", "citations": []}',
        "",
    ]
    monkeypatch.setattr(api_client.httpx, "Client", FakeClient)
    client = api_client.BackendClient("http://test")
    events = list(client.stream_chat("s1", "你好"))
    assert events[0] == ("meta", {"session_id": "s1", "message_id": "m1"})
    assert events[1][0] == "delta"
    assert events[-1][0] == "done"


def test_stream_chat_skips_invalid_json(monkeypatch):
    FakeClient.lines = [
        "event: delta",
        "data: not-json",
        "",
        "event: done",
        'data: {"final_text": "ok", "citations": []}',
        "",
    ]
    monkeypatch.setattr(api_client.httpx, "Client", FakeClient)
    client = api_client.BackendClient("http://test")
    events = list(client.stream_chat("s1", "hi"))
    assert len(events) == 1
    assert events[0][0] == "done"


def test_format_citations():
    text = api_client.format_citations([{"index": 1, "source_file": "a.md", "page_label": "第3行"}])
    assert "[1] a.md · 第3行" == text
