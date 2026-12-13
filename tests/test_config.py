from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from finrag.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Run each test from an empty dir (no stray .env) with no FINRAG_* / SEC_* vars set."""
    import os

    for key in list(os.environ):
        if key.startswith(("FINRAG_", "SEC_")):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_defaults_run_fully_offline() -> None:
    s = Settings()
    assert s.llm_provider == "offline"
    assert s.embedder == "lsa"
    assert s.nli_backend == "lexical"
    assert s.is_offline
    assert (s.top_k, s.candidate_k, s.rrf_k) == (6, 40, 60)
    assert (s.chunk_chars, s.chunk_overlap_chars) == (900, 150)
    assert (s.contradict_threshold, s.entail_threshold) == (0.6, 0.55)


def test_env_vars_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINRAG_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("FINRAG_TOP_K", "8")
    monkeypatch.setenv("FINRAG_ANTHROPIC_API_KEY", "test-not-a-real-key")
    s = get_settings()
    assert s.llm_provider == "ollama"
    assert s.top_k == 8
    assert not s.is_offline
    # Secrets never show up in reprs or logs.
    assert "test-not-a-real-key" not in repr(s)


def test_dotenv_file_is_read(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("FINRAG_EMBEDDER=bge\n")
    assert Settings().embedder == "bge"


@pytest.mark.parametrize("var", ["SEC_USER_AGENT", "FINRAG_SEC_USER_AGENT"])
def test_sec_user_agent_aliases(monkeypatch: pytest.MonkeyPatch, var: str) -> None:
    monkeypatch.setenv(var, "Test Agent test@example.com")
    assert Settings().sec_user_agent == "Test Agent test@example.com"


def test_invalid_values_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINRAG_LLM_PROVIDER", "gpt-who")
    with pytest.raises(ValidationError):
        Settings()


def test_sec_rate_limit_cannot_exceed_ten(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINRAG_SEC_MAX_REQUESTS_PER_SECOND", "20")
    with pytest.raises(ValidationError):
        Settings()


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()
