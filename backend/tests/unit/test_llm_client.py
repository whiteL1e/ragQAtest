from types import SimpleNamespace

import pytest

from app.core.exceptions import LLMError, LLMUnavailable
from app.llm.client import LLMClient


def _response(text: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _chunk(text: str):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


async def _stream(*chunks):
    for chunk in chunks:
        yield chunk


class _Completions:
    def __init__(self, results):
        self.results = list(results)

    async def create(self, **kwargs):
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class _FakeOpenAI:
    def __init__(self, results):
        self.chat = SimpleNamespace(completions=_Completions(results))


async def _no_sleep(_delay):
    return None


def _client(results, *, api_key="test-key", mode="api", max_retries=0):
    return LLMClient(
        base_url="http://localhost/v1",
        api_key=api_key,
        model="test-model",
        client=_FakeOpenAI(results),
        mode=mode,
        max_retries=max_retries,
    )


async def test_available_requires_api_mode_and_key():
    assert _client([]).available is True
    assert _client([], api_key="").available is False
    assert _client([], mode="extractive").available is False


async def test_complete_returns_content():
    client = _client([_response("你好")])
    assert await client.complete([{"role": "user", "content": "hi"}]) == "你好"


async def test_complete_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr("app.llm.client.asyncio.sleep", _no_sleep)
    client = _client([RuntimeError("temporary"), _response("ok")], max_retries=1)
    assert await client.complete([{"role": "user", "content": "hi"}]) == "ok"


async def test_complete_raises_llm_error_after_retries(monkeypatch):
    monkeypatch.setattr("app.llm.client.asyncio.sleep", _no_sleep)
    client = _client([RuntimeError("down")], max_retries=0)
    with pytest.raises(LLMError):
        await client.complete([{"role": "user", "content": "hi"}])


async def test_unavailable_client_raises():
    client = _client([], api_key="")
    with pytest.raises(LLMUnavailable):
        await client.complete([{"role": "user", "content": "hi"}])


async def test_stream_chat_yields_deltas():
    client = _client([_stream(_chunk("你"), _chunk("好"))])
    output = [part async for part in client.stream_chat([{"role": "user", "content": "hi"}])]
    assert output == ["你", "好"]


async def test_stream_retries_before_first_token(monkeypatch):
    monkeypatch.setattr("app.llm.client.asyncio.sleep", _no_sleep)
    client = _client([RuntimeError("temporary"), _stream(_chunk("ok"))], max_retries=1)
    output = [part async for part in client.stream_chat([{"role": "user", "content": "hi"}])]
    assert output == ["ok"]
