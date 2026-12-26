"""Bulk-ingest chapter files from the repository into SQLite + Qdrant."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.core.logging import configure_logging
from app.ingest.pipeline import IngestionPipeline
from app.services.container import build_services


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest a corpus directory")
    parser.add_argument("--path", default="data/uploads")
    parser.add_argument("--pattern", default="chapter*.md")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-index", action="store_true")
    args = parser.parse_args(argv)

    path = Path(args.path)
    if not path.exists():
        print(json.dumps({"error": "NOT_FOUND", "path": str(path)}, ensure_ascii=False))
        return 2

    configure_logging()
    container = build_services()
    files = sorted(path.glob(args.pattern))
    results = []
    counts = {"total": len(files), "indexed": 0, "duplicate": 0, "failed": 0, "chunks": 0}

    for file_path in files:
        with container.session_factory() as session:
            report = IngestionPipeline(session).ingest_file(file_path)
        if report.status == "indexed":
            counts["indexed"] += 1
            counts["chunks"] += report.chunk_count
            if not args.no_index:
                try:
                    container.indexer.index_document(report.doc_id)  # type: ignore[arg-type]
                except Exception as exc:
                    report.status = "failed"
                    report.error = str(exc)
                    counts["indexed"] -= 1
                    counts["chunks"] -= report.chunk_count
                    counts["failed"] += 1
        elif report.status == "duplicate":
            counts["duplicate"] += 1
        else:
            counts["failed"] += 1
        results.append(
            {
                "file": str(file_path),
                "status": report.status,
                "doc_id": report.doc_id,
                "chunk_count": report.chunk_count,
                "duplicate_chunks": report.duplicate_chunks,
                "error": report.error,
            }
        )

    payload = {"counts": counts, "results": results}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"files={counts['total']} indexed={counts['indexed']} "
            f"duplicate={counts['duplicate']} failed={counts['failed']} chunks={counts['chunks']}"
        )
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
