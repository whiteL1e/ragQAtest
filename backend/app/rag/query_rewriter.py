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
    rewritten = f"{previous_user} {question}".strip() if previous_user else question
    if re.match(r"^(你好|您好|hi|hello|嗨|谢谢|在吗|早上好|晚上好)", question, re.IGNORECASE):
        query_type = "chitchat"
    elif _QUOTED.search(question) or (len(question) <= 12 and not _QUESTION_WORDS.search(question)):
        query_type = "exact"
    elif any(word in question for word in ("对比", "比较", "区别", "异同")):
        query_type = "comparison"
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
