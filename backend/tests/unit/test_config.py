import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_settings_defaults():
    config = Settings(_env_file=None)
    assert config.embedding_dim == 1024
    assert config.chunk_size == 500
    assert config.chunk_overlap == 80
    assert config.cors_origins == ["http://localhost:8501"]
    assert config.llm_mode == "api"
    assert config.llm_available is False


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "EXTRACTIVE")
    monkeypatch.setenv("CORS_ORIGINS", "http://a.test, http://b.test")
    monkeypatch.setenv("FINAL_TOP_K", "3")
    config = Settings(_env_file=None)
    assert config.llm_mode == "extractive"
    assert config.cors_origins == ["http://a.test", "http://b.test"]
    assert config.final_top_k == 3


def test_cors_origins_accepts_json_array(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", '["http://a.test", "http://b.test"]')
    config = Settings(_env_file=None)
    assert config.cors_origins == ["http://a.test", "http://b.test"]


def test_invalid_chunk_overlap_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=500, chunk_overlap=600)


def test_embedding_dim_is_forced_to_1024():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_dim=768)


def test_final_top_k_cannot_exceed_fusion():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, final_top_k=30, fusion_top_k=20)


def test_unknown_llm_mode_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_mode="magic")


def test_llm_available_requires_key():
    config = Settings(_env_file=None, llm_api_key="abc")
    assert config.llm_available is True
    config = Settings(_env_file=None, llm_api_key="", llm_mode="api")
    assert config.llm_available is False
