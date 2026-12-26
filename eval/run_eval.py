"""Offline RAG evaluation CLI producing JSON and Markdown reports."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
for entry in (ROOT, BACKEND):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from app.rag.context_builder import build_context
from app.services.container import build_services

from eval.judges import CitationJudge
from eval.metrics import (
    answer_citation_accuracy,
    citation_precision,
    mrr,
    recall_at_k,
    refusal_accuracy,
)

ANSWER_TYPES = {"factoid", "comparison", "exact", "multi_turn"}
REQUIRED_FIELDS = {"id", "question", "query_type", "reference_answer"}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def load_dataset(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            missing = REQUIRED_FIELDS - set(row)
            if missing:
                raise ValueError(
                    f"Line {line_number} missing fields: {sorted(missing)}"
                )
            rows.append(row)
    return rows


def locate_gold_ids(rows: list[dict], chunks: list[Any]) -> dict[str, list[str]]:
    index = [(chunk.id, chunk.source_file, _normalize(chunk.text)) for chunk in chunks]
    mapping: dict[str, list[str]] = {}
    for row in rows:
        gold_ids: list[str] = []
        for evidence in row.get("gold_evidence", []) or []:
            snippet = _normalize(evidence.get("snippet", ""))
            source = evidence.get("source_file")
            if not snippet:
                continue
            for chunk_id, source_file, text in index:
                if source and source_file != source:
                    continue
                if snippet in text:
                    gold_ids.append(chunk_id)
                    break
        mapping[row["id"]] = list(dict.fromkeys(gold_ids))
    return mapping


def _sentence_with_citation(answer: str, index: int) -> str:
    """Return the sentence that ends with ``[index]``, marker included."""
    marker = re.compile(rf"\[{index}\]")
    boundary = re.compile(r"[。！？!?；;\n]")
    for match in marker.finditer(answer):
        prefix = answer[: match.start()]
        starts = [0, *(item.end() for item in boundary.finditer(prefix))]
        for start in reversed(starts):
            candidate = answer[start : match.end()].strip()
            candidate = re.sub(r"^[-*•]+\s*", "", candidate)
            if re.sub(r"\[\d+\]", "", candidate).strip():
                return candidate
    return answer.strip()


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [record for record in records if record["query_type"] in ANSWER_TYPES]
    unanswerable = [
        record for record in records if record["query_type"] == "unanswerable"
    ]

    def _aggregate(subset: list[dict[str, Any]]) -> dict[str, Any]:
        citation_judgments = [
            flag for record in subset for flag in record["citation_judgments"]
        ]
        return {
            "count": len(subset),
            "recall_at_5": round(
                sum(record["recall_at_5"] for record in subset) / len(subset), 4
            )
            if subset
            else 0.0,
            "mrr": round(
                sum(record["reciprocal_rank"] for record in subset) / len(subset), 4
            )
            if subset
            else 0.0,
            "citation_precision": round(citation_precision(citation_judgments), 4),
            "answer_citation_accuracy": round(
                answer_citation_accuracy(
                    record["citation_judgments"] for record in subset
                ),
                4,
            ),
        }

    overall = _aggregate(answerable)
    overall["refusal_accuracy"] = round(
        refusal_accuracy((True, record["refused"]) for record in unanswerable), 4
    )
    overall["unanswerable_count"] = len(unanswerable)

    by_type: dict[str, Any] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["query_type"]].append(record)
    for query_type, subset in sorted(grouped.items()):
        if query_type in ANSWER_TYPES:
            by_type[query_type] = _aggregate(subset)
        else:
            by_type[query_type] = {
                "count": len(subset),
                "refusal_accuracy": round(
                    refusal_accuracy((True, record["refused"]) for record in subset), 4
                ),
            }
    failures = [
        {
            "id": record["id"],
            "question": record["question"],
            "query_type": record["query_type"],
            "recall_at_5": record["recall_at_5"],
            "reciprocal_rank": record["reciprocal_rank"],
            "citations": len(record["citation_judgments"]),
            "refused": record["refused"],
        }
        for record in records
        if record["query_type"] in ANSWER_TYPES and record["recall_at_5"] < 1
    ][:20]
    return {"overall": overall, "by_type": by_type, "failures": failures}


def _markdown(report: dict[str, Any]) -> str:
    lines = ["# RAG 评测报告", "", f"生成时间：{report['generated_at']}", ""]
    lines += ["## 总体指标", "", "| 指标 | 值 |", "| --- | --- |"]
    for key, value in report["overall"].items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "## 分题型",
        "",
        "| 题型 | 数量 | Recall@5 | MRR | 引用准确率 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for query_type, values in report["by_type"].items():
        lines.append(
            f"| {query_type} | {values.get('count', 0)} | {values.get('recall_at_5', '-')} | "
            f"{values.get('mrr', '-')} | {values.get('citation_precision', '-')} |"
        )
    if report["failures"]:
        lines += ["", "## 失败样例", ""]
        for failure in report["failures"]:
            lines.append(
                f"- `{failure['id']}` {failure['question']} "
                f"(Recall@5={failure['recall_at_5']}, RR={failure['reciprocal_rank']})"
            )
    return "\n".join(lines) + "\n"


async def evaluate(
    dataset: list[dict[str, Any]],
    container,
    judge: CitationJudge,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    from app.db.models import Chunk
    from sqlalchemy import select

    with container.session_factory() as session:
        chunks = list(session.scalars(select(Chunk)))
    chunk_map = {chunk.id: chunk.text for chunk in chunks}
    gold_map = locate_gold_ids(dataset, chunks)
    rows = dataset[:limit] if limit else dataset
    records: list[dict[str, Any]] = []

    for row in rows:
        history = row.get("history") or []
        result = await container.retriever.retrieve(row["question"], history)
        ranked_ids = [candidate.chunk_id for candidate in result.candidates]
        gold_ids = gold_map.get(row["id"], [])
        answer_text = ""
        refused = False
        judgments: list[bool] = []

        bundle = build_context(result.selected, result.candidates)
        generated = None
        async for event in container.generator.generate(
            row["question"], result, bundle, history
        ):
            if event.type == "done" and event.answer is not None:
                generated = event.answer
        if generated is None:
            refused = True
        else:
            answer_text = generated.text
            refused = generated.refused
            if row["query_type"] in ANSWER_TYPES:
                for citation in generated.citations:
                    sentence = _sentence_with_citation(answer_text, citation.index)
                    chunk_text = chunk_map.get(citation.chunk_id, citation.snippet)
                    verdict = await judge.judge(row["question"], sentence, chunk_text)
                    judgments.append(bool(verdict.get("supported")))

        records.append(
            {
                "id": row["id"],
                "question": row["question"],
                "query_type": row["query_type"],
                "answer": answer_text,
                "refused": refused,
                "recall_at_5": recall_at_k(ranked_ids, gold_ids),
                "reciprocal_rank": mrr(ranked_ids, gold_ids),
                "citation_judgments": judgments,
                "gold_ids": gold_ids,
                "rewritten_query": result.rewritten_query,
            }
        )
    return records


async def run(args: argparse.Namespace) -> int:
    dataset_path = Path(args.dataset)
    try:
        dataset = load_dataset(dataset_path)
    except (OSError, ValueError) as exc:
        print(f"dataset error: {exc}", file=sys.stderr)
        return 2

    container = build_services()
    if args.mode == "extractive":
        container.generator.llm_mode = "extractive"
        container.rewriter.enabled = False
    judge = CitationJudge(None if args.no_judge else container.llm)
    records = await evaluate(dataset, container, judge, limit=args.limit)
    summary = summarize(records)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": str(dataset_path),
        "records": records,
        **summary,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"report-{timestamp}.json"
    md_path = output_dir / f"report-{timestamp}.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path.write_text(_markdown(report), encoding="utf-8")
    print(f"report: {json_path}")
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))
    overall = summary["overall"]
    refusal_ok = (
        overall["unanswerable_count"] == 0 or overall["refusal_accuracy"] >= 0.80
    )
    passed = (
        overall["recall_at_5"] >= 0.80
        and overall["mrr"] >= 0.60
        and overall["citation_precision"] >= 0.85
        and refusal_ok
    )
    return 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run offline RAG evaluation")
    parser.add_argument("--dataset", default=str(ROOT / "eval" / "dataset.jsonl"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", default=str(ROOT / "eval" / "reports"))
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--mode", choices=["api", "extractive"], default="api")
    args = parser.parse_args(argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
