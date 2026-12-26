"""Citation judges: LLM-as-judge with a lexical overlap fallback."""

from __future__ import annotations

import json
import re

from app.llm.prompts import JUDGE_SYSTEM, JUDGE_USER
from app.rag.bm25_index import tokenize


class CitationJudge:
    def __init__(
        self, llm=None, *, threshold: float = 0.5, max_retries: int = 1
    ) -> None:
        self.llm = llm
        self.threshold = threshold
        self.max_retries = max_retries

    async def judge(self, question: str, sentence: str, chunk_text: str) -> dict:
        if self.llm is not None and getattr(self.llm, "available", False):
            prompt = JUDGE_USER.format(
                question=question, sentence=sentence, chunk=chunk_text[:1500]
            )
            for attempt in range(self.max_retries + 1):
                try:
                    raw = await self.llm.complete(
                        [
                            {"role": "system", "content": JUDGE_SYSTEM},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.0,
                        max_tokens=200,
                    )
                    parsed = self._parse(raw)
                    if parsed is not None:
                        return parsed
                except Exception:  # noqa: BLE001 - fall back to a conservative verdict
                    if attempt >= self.max_retries:
                        break
            return {"supported": False, "reason": "judge_error", "judge_error": True}
        return self._fallback(sentence, chunk_text)

    @staticmethod
    def _parse(raw: str) -> dict | None:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        raw_supported = data.get("supported", False)
        if isinstance(raw_supported, bool):
            supported = raw_supported
        elif isinstance(raw_supported, str):
            supported = raw_supported.strip().lower() == "true"
        else:
            supported = bool(raw_supported)
        return {
            "supported": supported,
            "reason": str(data.get("reason", "")),
        }

    def _fallback(self, sentence: str, chunk_text: str) -> dict:
        sentence_tokens = set(tokenize(re.sub(r"\[\d+\]", "", sentence)))
        if not sentence_tokens:
            return {"supported": False, "reason": "no_tokens"}
        chunk_tokens = set(tokenize(chunk_text))
        overlap = len(sentence_tokens & chunk_tokens) / len(sentence_tokens)
        return {
            "supported": overlap >= self.threshold,
            "reason": f"lexical_overlap={overlap:.2f}",
        }
