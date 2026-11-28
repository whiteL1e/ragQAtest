"""Grounded answer generation with refusal, extractive and streaming modes."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator

from app.core.config import settings
from app.core.exceptions import LLMUnavailable
from app.core.logging import log_event
from app.llm.prompts import (
    CHITCHAT_SYSTEM,
    INSUFFICIENT_SENTINEL,
    REFUSAL_TEXT,
    build_answer_messages,
)
from app.rag.citations import validate
from app.rag.types import ContextBundle, GeneratedAnswer, GenerationEvent, RetrievalResult


class GroundedGenerator:
    def __init__(
        self,
        llm=None,
        *,
        score_threshold: float | None = None,
        refusal_text: str = REFUSAL_TEXT,
        llm_mode: str | None = None,
    ) -> None:
        self.llm = llm
        self.score_threshold = (
            settings.rerank_score_threshold if score_threshold is None else score_threshold
        )
        self.refusal_text = refusal_text
        self.llm_mode = llm_mode or settings.llm_mode

    @property
    def _llm_ready(self) -> bool:
        return (
            self.llm_mode == "api"
            and self.llm is not None
            and bool(getattr(self.llm, "available", False))
        )

    async def generate(
        self,
        question: str,
        result: RetrievalResult,
        bundle: ContextBundle,
        history: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[GenerationEvent]:
        started = time.perf_counter()

        if result.query_type == "chitchat":
            async for event in self._chitchat(question, started):
                yield event
            return

        if not result.selected or result.max_score < self.score_threshold:
            answer = GeneratedAnswer(
                text=self.refusal_text,
                citations=[],
                refused=True,
                mode="refusal",
                timings={"generation_ms": round((time.perf_counter() - started) * 1000, 2)},
            )
            yield GenerationEvent(type="delta", text=self.refusal_text)
            yield GenerationEvent(type="done", answer=answer)
            return

        if not self._llm_ready:
            answer = self._extractive(bundle, started)
            yield GenerationEvent(type="delta", text=answer.text)
            yield GenerationEvent(type="done", answer=answer)
            return

        produced = False
        accumulated = ""
        try:
            messages = build_answer_messages(question, bundle, history)
            async for delta in self.llm.stream_chat(messages):
                if INSUFFICIENT_SENTINEL in (accumulated + delta):
                    accumulated = INSUFFICIENT_SENTINEL
                    break
                produced = True
                accumulated += delta
                yield GenerationEvent(type="delta", text=delta)
        except LLMUnavailable:
            answer = self._extractive(bundle, started)
            yield GenerationEvent(type="delta", text=answer.text)
            yield GenerationEvent(type="done", answer=answer)
            return
        except Exception as exc:
            log_event("generation_llm_error", error=str(exc))
            if not produced:
                answer = self._extractive(bundle, started)
                yield GenerationEvent(type="delta", text=answer.text)
                yield GenerationEvent(type="done", answer=answer)
                return
            accumulated = accumulated or ""

        clean_text, citations, refused = validate(accumulated, bundle)
        answer = GeneratedAnswer(
            text=clean_text,
            citations=citations,
            refused=refused,
            mode="llm",
            timings={"generation_ms": round((time.perf_counter() - started) * 1000, 2)},
        )
        yield GenerationEvent(type="done", answer=answer)

    async def _chitchat(self, question: str, started: float) -> AsyncIterator[GenerationEvent]:
        if not self._llm_ready:
            text = "你好！我是知识库问答助手，可以基于已上传的文档回答问题。"
            yield GenerationEvent(type="delta", text=text)
            yield GenerationEvent(
                type="done",
                answer=GeneratedAnswer(
                    text=text,
                    citations=[],
                    refused=False,
                    mode="chitchat",
                    timings={"generation_ms": round((time.perf_counter() - started) * 1000, 2)},
                ),
            )
            return
        accumulated = ""
        try:
            async for delta in self.llm.stream_chat(
                [
                    {"role": "system", "content": CHITCHAT_SYSTEM},
                    {"role": "user", "content": question},
                ]
            ):
                accumulated += delta
                yield GenerationEvent(type="delta", text=delta)
        except Exception as exc:
            log_event("chitchat_llm_error", error=str(exc))
            if not accumulated:
                accumulated = "你好！我是知识库问答助手，可以基于已上传的文档回答问题。"
                yield GenerationEvent(type="delta", text=accumulated)
        yield GenerationEvent(
            type="done",
            answer=GeneratedAnswer(
                text=accumulated,
                citations=[],
                refused=False,
                mode="chitchat",
                timings={"generation_ms": round((time.perf_counter() - started) * 1000, 2)},
            ),
        )

    def _extractive(self, bundle: ContextBundle, started: float) -> GeneratedAnswer:
        parts = ["根据知识库中的相关内容："]
        for item in bundle.items[:3]:
            snippet = item.text.strip().replace("\n", " ")
            if len(snippet) > 220:
                snippet = snippet[:220] + "…"
            parts.append(f"- {snippet} [{item.index}]")
        text = "\n".join(parts)
        clean_text, citations, refused = validate(text, bundle)
        return GeneratedAnswer(
            text=clean_text,
            citations=citations,
            refused=refused,
            mode="extractive",
            timings={"generation_ms": round((time.perf_counter() - started) * 1000, 2)},
        )
