"""Rebuild the Qdrant index for every document stored in SQLite."""

from __future__ import annotations

import argparse
import json
import sys

from app.core.logging import configure_logging
from app.services.container import build_services


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild the vector index")
    parser.add_argument("--doc-id", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    configure_logging()
    container = build_services()
    if container.store is None:
        print(json.dumps({"error": "QDRANT_UNAVAILABLE"}, ensure_ascii=False))
        return 2

    if args.doc_id:
        doc_ids = [args.doc_id]
    else:
        doc_ids = [doc.id for doc in container.documents.list_documents()]

    output = []
    for doc_id in doc_ids:
        try:
            points = container.indexer.reindex_doc(doc_id)
            output.append({"doc_id": doc_id, "points": points, "status": "indexed"})
        except Exception as exc:
            output.append({"doc_id": doc_id, "status": "failed", "error": str(exc)})

    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        for item in output:
            print(item)
    return 0 if all(item["status"] == "indexed" for item in output) else 1


if __name__ == "__main__":
    sys.exit(main())
