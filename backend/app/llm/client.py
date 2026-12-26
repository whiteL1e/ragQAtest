"""OpenAI-compatible async LLM client with streaming and retries."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from app.core.config import settings
from app.core.exceptions import LLMError, LLMUnavailable
from app.core.logging import log_event


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float = 60.0,
        client: Any = None,
        mode: str | None = None,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url or settings.llm_base_url
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.model = model or settings.llm_model
        self.temperature = settings.llm_temperature if temperature is None else temperature
        self.max_tokens = settings.llm_max_tokens if max_tokens is None else max_tokens
        self.timeout = timeout
        self.mode = (mode or settings.llm_mode).lower()
        self.max_retries = max_retries
        self._client = client

    @property
    def available(self) -> bool:
        return self.mode == "api" and bool(self.api_key.strip())

    def _client_or_raise(self) -> Any:
        if not self.available:
            raise LLMUnavailable("LLM is disabled or missing an API key")
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout,
            )
        return self._client

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        client = self._client_or_raise()
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature if temperature is None else temperature,
                    max_tokens=self.max_tokens if max_tokens is None else max_tokens,
                )
                content = response.choices[0].message.content or ""
                log_event("llm_complete", model=self.model, chars=len(content))
                return content
            except Exception as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                await asyncio.sleep(0.5 * (2**attempt))
        raise LLMError(f"LLM request failed: {last_error}")

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        client = self._client_or_raise()
        attempt = 0
        while True:
            produced = False
            try:
                stream = await client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature if temperature is None else temperature,
                    max_tokens=self.max_tokens if max_tokens is None else max_tokens,
                    stream=True,
                )
                async for chunk in stream:
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    text = getattr(delta, "content", None) if delta else None
                    if text:
                        produced = True
                        yield text
                return
            except Exception as exc:
                if produced or attempt >= self.max_retries:
                    raise LLMError(f"LLM stream failed: {exc}") from exc
                attempt += 1
                await asyncio.sleep(0.5 * (2**attempt))
