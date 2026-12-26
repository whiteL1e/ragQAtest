"""Multi-turn query rewriting with an offline heuristic fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from app.core.logging import log_event
from app.llm.prompts import build_rewrite_messages

_QUOTED = re.compile(r"[\"'“”‘’`]")
_QUESTION_WORDS = re.compile(r"什么|如何|为什么|哪些|怎么|吗|呢|？|\?|谁|何时|哪里|多少")
_ALLOWED_TYPES = {"factoid", "comparison", "exact", "chitchat"}
_REFERENTIAL = re.compile(
    r"(它|它们|(?<!其)他|她|这个|那个|这些|那些|上述|(?<!应)该|此(?!前|外)|(?<!尤)其(?!他|中|实))"
)
_FOLLOW_UP_PREFIX = re.compile(r"^(那|那么|还有|另外|然后|继续|再)")
_SHORT_FOLLOW_UP = re.compile(r"^(为什么|为何|怎么|如何|然后呢?|还有呢?|继续)[？?]?$")
_CHITCHAT = re.compile(
    r"^(?:你好|您好|嗨|谢谢|在吗|早上好|晚上好|(?:hi|hello)\b)[!！。.~～\s]*$",
    re.IGNORECASE,
)


def needs_history(question: str) -> bool:
    """Only expand a question with history when it actually refers back."""
    text = question.strip()
    if not text:
        return False
    return bool(
        _REFERENTIAL.search(text) or _FOLLOW_UP_PREFIX.match(text) or _SHORT_FOLLOW_UP.match(text)
    )


@dataclass
class RewriteResult:
    rewritten_query: str
    query_type: str = "factoid"
    sub_queries: list[str] = field(default_factory=list)


def heuristic_rewrite(question: str, history: list[dict[str, str]] | None = None) -> RewriteResult:
    question = question.strip()
    previous_user = ""
    for message in reversed(history or []):
        if message.get("role") == "user" and message.get("content"):
            previous_user = message["content"].strip()
            break
    rewritten = (
        f"{previous_user} {question}".strip()
        if previous_user and needs_history(question)
        else question
    )
    if _CHITCHAT.match(question):
        query_type = "chitchat"
    elif any(word in question for word in ("对比", "比较", "区别", "异同")):
        query_type = "comparison"
    elif _QUOTED.search(question) or (len(question) <= 12 and not _QUESTION_WORDS.search(question)):
        query_type = "exact"
    else:
        query_type = "factoid"
    return RewriteResult(rewritten_query=rewritten, query_type=query_type)


class QueryRewriter:
    def __init__(self, llm=None, *, enabled: bool = True) -> None:
        self.llm = llm
        self.enabled = enabled

    async def rewrite(
        self, question: str, history: list[dict[str, str]] | None = None
    ) -> RewriteResult:
        if not self.enabled or self.llm is None or not getattr(self.llm, "available", False):
            return heuristic_rewrite(question, history)
        try:
            raw = await self.llm.complete(
                build_rewrite_messages(question, history),
                temperature=0.0,
                max_tokens=300,
            )
        except Exception as exc:
            log_event("rewrite_fallback", error=str(exc))
            return heuristic_rewrite(question, history)
        parsed = self._parse(raw)
        if parsed is None:
            return heuristic_rewrite(question, history)
        return parsed

    @staticmethod
    def _parse(raw: str) -> RewriteResult | None:
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        rewritten = str(data.get("rewritten_query") or "").strip()
        if not rewritten:
            return None
        query_type = str(data.get("query_type") or "factoid").lower()
        if query_type not in _ALLOWED_TYPES:
            query_type = "factoid"
        sub_queries = data.get("sub_queries") or []
        if not isinstance(sub_queries, list):
            sub_queries = []
        cleaned = [str(item).strip() for item in sub_queries if str(item).strip()][:3]
        return RewriteResult(rewritten, query_type, cleaned)
