import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from eval.run_eval import (  # noqa: E402
    _sentence_with_citation,
    load_dataset,
    locate_gold_ids,
    summarize,
)


def record(
    query_type: str,
    *,
    recall: float = 1.0,
    rr: float = 1.0,
    judgments: list[bool] | None = None,
    refused: bool = False,
):
    return {
        "id": "id-" + query_type,
        "question": "问题",
        "query_type": query_type,
        "recall_at_5": recall,
        "reciprocal_rank": rr,
        "citation_judgments": judgments if judgments is not None else [True],
        "refused": refused,
    }


def test_summarize_overall_and_by_type():
    records = [
        record("factoid"),
        record("factoid", recall=0.0, rr=0.0, judgments=[False]),
        record("exact"),
        record("unanswerable", refused=True, judgments=[]),
        record("unanswerable", refused=False, judgments=[]),
    ]
    summary = summarize(records)
    assert summary["overall"]["count"] == 3
    assert summary["overall"]["recall_at_5"] == round(2 / 3, 4)
    assert summary["overall"]["refusal_accuracy"] == 0.5
    assert summary["by_type"]["factoid"]["count"] == 2
    assert len(summary["failures"]) == 1


def test_summarize_empty():
    summary = summarize([])
    assert summary["overall"]["count"] == 0
    assert summary["overall"]["recall_at_5"] == 0.0


def test_dataset_file_has_expected_distribution():
    path = Path(__file__).resolve().parents[3] / "eval" / "dataset.jsonl"
    rows = load_dataset(path)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["query_type"]] = counts.get(row["query_type"], 0) + 1
    assert len(rows) == 50
    assert counts == {
        "factoid": 20,
        "comparison": 10,
        "exact": 10,
        "unanswerable": 5,
        "multi_turn": 5,
    }
    answerable = [row for row in rows if row["query_type"] != "unanswerable"]
    assert all(row["gold_evidence"] for row in answerable)
    assert len({row["id"] for row in rows}) == 50
    for row in rows:
        assert row["question"]
        assert row["reference_answer"]


def test_sentence_with_citation_handles_spaced_marker():
    answer = "根据知识库中的相关内容：\n- 项目背景介绍。\n- Kimi K3 总参数量约为 2.8 万亿。 [1]\n"
    assert _sentence_with_citation(answer, 1) == "Kimi K3 总参数量约为 2.8 万亿。 [1]"


def test_sentence_with_citation_handles_inline_marker():
    answer = "Kimi K3 的总参数量约为 2.8 万亿[1]。"
    assert _sentence_with_citation(answer, 1) == "Kimi K3 的总参数量约为 2.8 万亿[1]"


def test_load_dataset_rejects_missing_fields(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing fields"):
        load_dataset(path)


def test_load_dataset_rejects_invalid_json(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_dataset(path)


def test_locate_gold_ids_maps_snippet_and_source():
    chunks = [
        SimpleNamespace(id="c1", source_file="a.md", text="退款政策适用于七天内。"),
        SimpleNamespace(id="c2", source_file="b.md", text="退款政策适用于七天内。"),
        SimpleNamespace(id="c3", source_file="a.md", text="无关内容。"),
    ]
    rows = [
        {
            "id": "q1",
            "gold_evidence": [{"source_file": "a.md", "snippet": "退款政策适用于七天内。"}],
        },
        {
            "id": "q2",
            "gold_evidence": [
                {"source_file": "b.md", "snippet": "退款政策适用于 七天内。"},
                {"source_file": "a.md", "snippet": "不存在"},
            ],
        },
    ]
    mapping = locate_gold_ids(rows, chunks)
    assert mapping["q1"] == ["c1"]
    assert mapping["q2"] == ["c2"]
