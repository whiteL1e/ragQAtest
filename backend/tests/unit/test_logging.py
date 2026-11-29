import io
import json

from app.core.logging import configure_logging, log_event, reset_request_id, set_request_id


def test_log_event_emits_json_with_request_id():
    stream = io.StringIO()
    configure_logging("INFO", stream)
    token = set_request_id("req-123")
    try:
        log_event("retrieval", candidates=5, duration_ms=12.5)
    finally:
        reset_request_id(token)
    payload = json.loads(stream.getvalue().strip().splitlines()[-1])
    assert payload["event"] == "retrieval"
    assert payload["request_id"] == "req-123"
    assert payload["candidates"] == 5
    assert payload["duration_ms"] == 12.5
    assert payload["level"] == "INFO"


def test_sensitive_fields_are_redacted():
    stream = io.StringIO()
    configure_logging("INFO", stream)
    log_event("llm_call", api_key="sk-secret-value", authorization="Bearer abc")
    payload = json.loads(stream.getvalue().strip().splitlines()[-1])
    assert payload["api_key"] == "<redacted>"
    assert payload["authorization"] == "<redacted>"


def test_unserializable_fields_do_not_raise():
    stream = io.StringIO()
    configure_logging("INFO", stream)
    log_event("weird", payload=object())
    payload = json.loads(stream.getvalue().strip().splitlines()[-1])
    assert "object" in payload["payload"]
