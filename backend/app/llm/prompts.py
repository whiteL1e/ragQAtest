"""Prompt templates shared by rewrite, answer, chit-chat and judge flows."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.rag.types import ContextBundle

INSUFFICIENT_SENTINEL = "INSUFFICIENT_EVIDENCE"

REFUSAL_TEXT = (
    "根据当前知识库，我找不到足够可靠的依据来回答这个问题。你可以补充相关文档，或换一种问法。"
)

ANSWER_SYSTEM = """你是严谨的中文知识库问答助手。请严格遵守以下五条约束：
1. 只能使用 <context> 中的信息回答；不得使用任何外部知识或常识补充。
2. 每个事实性句子末尾必须标注引用编号，格式为 [n]；n 必须是上下文中的编号。
3. 如果上下文不足以回答问题，只输出 INSUFFICIENT_EVIDENCE，不要猜测。
4. 不得编造来源、页码、行号或引用编号。
5. 使用与用户相同的语言回答。
"""

REWRITE_SYSTEM = """你是检索查询改写器。根据对话历史把用户当前问题改写为适合知识库检索的独立查询。
只输出 JSON，不要输出解释。格式：
{"rewritten_query": "…", "query_type": "factoid|comparison|exact|chitchat", "sub_queries": ["…"]}
要求：
- 消解“它/这个/上述”等指代，补全对话中的主题。
- query_type：事实型 factoid；比较型 comparison；带引号/术语精确查询 exact；寒暄 chitchat。
- comparison 可拆出最多 3 条 sub_queries，其余情况返回空数组。
"""

REWRITE_USER = """对话历史：
{history}

当前问题：{question}
"""

CHITCHAT_SYSTEM = """你是友好的中文助理。当前问题属于寒暄或闲聊，不需要检索知识库。
直接简短回答，不要编造知识库内容，也不要添加引用编号。
"""

JUDGE_SYSTEM = """你是引用判定器。判断给定答案句子是否被所引用的资料片段支持。
只输出 JSON：{"supported": true|false, "reason": "…"}
"""

JUDGE_USER = """问题：{question}
答案句子：{sentence}
引用片段：{chunk}
"""

ANSWER_USER = """<context>
{context}
</context>

对话历史：
{history}

用户问题：{question}

请依据上述上下文回答，并为每个事实性句子标注 [n] 引用。"""


def render_context(bundle: ContextBundle) -> str:
    if not bundle.items:
        return ""
    lines = []
    for item in bundle.items:
        lines.append(f"[{item.index}] 来源：{item.source_file} · {item.page_label}\n{item.text}")
    return "\n\n".join(lines)


def build_answer_messages(
    question: str, bundle: ContextBundle, history: list[dict[str, str]] | None = None
) -> list[dict[str, str]]:
    context = render_context(bundle)
    if not context:
        raise ValueError("Context is required for answer generation")
    history_text = "\n".join(f"{m['role']}: {m['content']}" for m in (history or [])[-12:])
    return [
        {"role": "system", "content": ANSWER_SYSTEM},
        {
            "role": "user",
            "content": ANSWER_USER.format(
                context=context, question=question, history=history_text or "（无）"
            ),
        },
    ]


def build_rewrite_messages(
    question: str, history: list[dict[str, str]] | None = None
) -> list[dict[str, str]]:
    history_text = "\n".join(f"{m['role']}: {m['content']}" for m in (history or [])[-12:])
    return [
        {"role": "system", "content": REWRITE_SYSTEM},
        {
            "role": "user",
            "content": REWRITE_USER.format(history=history_text or "（无）", question=question),
        },
    ]
