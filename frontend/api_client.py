"""HTTP client used by the Streamlit frontend, including SSE parsing."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")


class BackendError(RuntimeError):
    def __init__(self, message: str, *, code: str = "BACKEND_ERROR", status: int = 0) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class BackendClient:
    def __init__(self, base_url: str | None = None, timeout: float = 120.0) -> None:
        self.base_url = (base_url or BACKEND_URL).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
            response = client.request(method, path, **kwargs)
        if response.status_code >= 400:
            try:
                error = response.json().get("error", {})
            except Exception:
                error = {}
            raise BackendError(
                error.get("message", response.text or "Request failed"),
                code=error.get("code", "BACKEND_ERROR"),
                status=response.status_code,
            )
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def health(self) -> dict:
        return self._request("GET", "/api/health")

    def create_session(self, title: str | None = None) -> dict:
        return self._request("POST", "/api/sessions", json={"title": title})

    def list_sessions(self) -> list[dict]:
        return self._request("GET", "/api/sessions")

    def delete_session(self, session_id: str) -> None:
        self._request("DELETE", f"/api/sessions/{session_id}")

    def messages(self, session_id: str) -> list[dict]:
        return self._request("GET", f"/api/sessions/{session_id}/messages")

    def list_documents(self) -> list[dict]:
        return self._request("GET", "/api/documents")

    def upload_document(
        self, filename: str, data: bytes, replace_doc_id: str | None = None
    ) -> dict:
        files = {"file": (filename, data, "application/octet-stream")}
        form = {"replace_doc_id": replace_doc_id} if replace_doc_id else None
        return self._request("POST", "/api/documents/upload", files=files, data=form)

    def delete_document(self, doc_id: str) -> None:
        self._request("DELETE", f"/api/documents/{doc_id}")

    def reindex_document(self, doc_id: str) -> dict:
        return self._request("POST", f"/api/documents/{doc_id}/reindex")

    def stream_chat(
        self, session_id: str, message: str, top_k: int | None = None
    ) -> Iterator[tuple[str, dict]]:
        payload: dict[str, Any] = {"session_id": session_id, "message": message}
        if top_k:
            payload["top_k"] = top_k
        event_name = ""
        with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
            with client.stream("POST", "/api/chat/stream", json=payload) as response:
                if response.status_code >= 400:
                    response.read()
                    raise BackendError(
                        response.text or "Chat request failed", status=response.status_code
                    )
                for line in response.iter_lines():
                    line = line.strip("\r")
                    if not line:
                        event_name = ""
                        continue
                    if line.startswith("event:"):
                        event_name = line[6:].strip()
                        continue
                    if line.startswith("data:"):
                        raw = line[5:].strip()
                        if not raw:
                            continue
                        try:
                            data = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        yield event_name or "message", data


def format_citations(citations: list[dict]) -> str:
    if not citations:
        return ""
    lines = []
    for citation in citations:
        lines.append(
            f"[{citation.get('index')}] {citation.get('source_file')} · "
            f"{citation.get('page_label')}"
        )
    return "\n".join(lines)
