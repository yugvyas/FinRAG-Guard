"""HTTP providers against httpx.MockTransport: no network, no keys."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from finrag.config import Settings
from finrag.generation import SYSTEM_PROMPT
from finrag.ingest.loader import load_corpus
from finrag.llm.providers import (
    FALLBACK_BETA,
    AnthropicLLM,
    ExtractiveLLM,
    HTTPPoster,
    LLMError,
    LLMRefusal,
    OllamaLLM,
    OpenAICompatibleLLM,
    make_llm,
)
from finrag.pipeline import Pipeline
from finrag.retrieval.index import HybridIndex
from finrag.text import extract_citations

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"
ANSWER = "Net income was $688 million in fiscal 2024 [1]."


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


class Recorder:
    """Answers each request with the next queued response and keeps the requests."""

    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def body(self, i: int = 0) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.requests[i].content)
        return data


def _anthropic_ok(text: str = ANSWER, **extra: Any) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}],
            "stop_reason": "end_turn",
            **extra,
        },
    )


def _settings(**kw: Any) -> Settings:
    return Settings(**{"anthropic_api_key": "test-key", **kw})


# --- anthropic -------------------------------------------------------------------------------


def test_anthropic_request_shape() -> None:
    rec = Recorder(_anthropic_ok())
    llm = AnthropicLLM(_settings(llm_provider="anthropic"), _client(rec))
    assert llm.complete("SYS", "PROMPT") == ANSWER
    req = rec.requests[0]
    assert str(req.url) == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == "test-key"
    assert req.headers["anthropic-version"] == "2026-10-21"
    assert req.headers["anthropic-beta"] == FALLBACK_BETA
    body = rec.body()
    assert body["model"] == "claude-opus-5-5"
    assert body["system"] == "SYS"
    assert body["messages"] == [{"role": "user", "content": "PROMPT"}]
    assert body["output_config"] == {"effort": "medium"}
    assert body["fallbacks"] == "default"
    assert "temperature" not in body  # current Claude models reject sampling parameters
    assert llm.name == "anthropic:claude-opus-5-5"


def test_anthropic_without_fallbacks_sends_no_beta() -> None:
    rec = Recorder(_anthropic_ok())
    AnthropicLLM(_settings(anthropic_fallbacks=False), _client(rec)).complete("S", "P")
    assert "anthropic-beta" not in rec.requests[0].headers
    assert "fallbacks" not in rec.body()


def test_anthropic_refusal_and_empty_answers() -> None:
    refusal = httpx.Response(
        200, json={"content": [], "stop_reason": "refusal", "stop_details": {"category": "cyber"}}
    )
    with pytest.raises(LLMRefusal, match="cyber"):
        AnthropicLLM(_settings(), _client(Recorder(refusal))).complete("S", "P")
    truncated = httpx.Response(200, json={"content": [], "stop_reason": "max_tokens"})
    with pytest.raises(LLMError, match="ANTHROPIC_MAX_TOKENS"):
        AnthropicLLM(_settings(), _client(Recorder(truncated))).complete("S", "P")


def test_anthropic_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("FINRAG_ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        AnthropicLLM(Settings(_env_file=None, llm_provider="anthropic"))  # type: ignore[call-arg]


# --- openai-compatible and ollama ------------------------------------------------------------


def test_openai_compatible_request_shape() -> None:
    reply = httpx.Response(200, json={"choices": [{"message": {"content": ANSWER}}]})
    rec = Recorder(reply)
    s = Settings(llm_provider="openai", llm_model="qwen2.5-7b", openai_api_key="sk-test",
                 openai_base_url="http://localhost:8000/v1/")  # fmt: skip
    assert OpenAICompatibleLLM(s, _client(rec)).complete("SYS", "PROMPT") == ANSWER
    req = rec.requests[0]
    assert str(req.url) == "http://localhost:8000/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sk-test"
    body = rec.body()
    assert body["model"] == "qwen2.5-7b"
    assert body["messages"][0] == {"role": "system", "content": "SYS"}
    assert body["temperature"] == 0.0 and body["max_tokens"] == 700


def test_openai_compatible_local_server_needs_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    rec = Recorder(httpx.Response(200, json={"choices": [{"message": {"content": "x [1]."}}]}))
    s = Settings(_env_file=None, llm_provider="openai", llm_model="m")  # type: ignore[call-arg]
    OpenAICompatibleLLM(s, _client(rec)).complete("S", "P")
    assert "authorization" not in rec.requests[0].headers


def test_openai_compatible_bad_response() -> None:
    rec = Recorder(httpx.Response(200, json={"error": "nope"}))
    with pytest.raises(LLMError, match="Unexpected"):
        OpenAICompatibleLLM(Settings(llm_model="m"), _client(rec)).complete("S", "P")


def test_ollama_request_shape() -> None:
    rec = Recorder(httpx.Response(200, json={"message": {"role": "assistant", "content": ANSWER}}))
    llm = OllamaLLM(Settings(llm_provider="ollama"), _client(rec))
    assert llm.complete("SYS", "PROMPT") == ANSWER
    assert str(rec.requests[0].url) == "http://localhost:11434/api/chat"
    body = rec.body()
    assert body["model"] == "llama3.1:8b" and body["stream"] is False
    assert body["options"] == {"temperature": 0.0, "num_predict": 700}


# --- retries ---------------------------------------------------------------------------------


def _poster(rec: Recorder, retries: int = 3) -> tuple[HTTPPoster, list[float]]:
    sleeps: list[float] = []
    return HTTPPoster(_client(rec), retries, sleep=sleeps.append), sleeps


def test_retries_429_and_5xx_with_backoff() -> None:
    rec = Recorder(
        httpx.Response(429, headers={"retry-after": "3"}),
        httpx.Response(529),
        httpx.Response(503),
        httpx.Response(200, json={"ok": True}),
    )
    poster, sleeps = _poster(rec)
    assert poster.post("http://x/y", {}, {}) == {"ok": True}
    assert sleeps == [3.0, 2.0, 4.0]


def test_retries_network_errors() -> None:
    rec = Recorder(httpx.ConnectError("refused"), httpx.Response(200, json={"ok": 1}))
    poster, sleeps = _poster(rec)
    assert poster.post("http://x/y", {}, {}) == {"ok": 1}
    assert sleeps == [1.0]


def test_client_errors_are_not_retried() -> None:
    rec = Recorder(httpx.Response(400, json={"error": "bad model"}))
    poster, sleeps = _poster(rec)
    with pytest.raises(LLMError, match="HTTP 400"):
        poster.post("http://x/y", {}, {})
    assert sleeps == [] and len(rec.requests) == 1


def test_gives_up_after_max_retries() -> None:
    rec = Recorder(*[httpx.Response(500) for _ in range(3)])
    poster, sleeps = _poster(rec, retries=2)
    with pytest.raises(LLMError, match="HTTP 500"):
        poster.post("http://x/y", {}, {})
    assert len(rec.requests) == 3 and sleeps == [1.0, 2.0]


# --- choosing a provider ---------------------------------------------------------------------


def test_model_defaults_per_provider() -> None:
    assert Settings(llm_provider="anthropic").llm_model_name == "claude-opus-5-5"
    assert Settings(llm_provider="ollama").llm_model_name == "llama3.1:8b"
    assert Settings(llm_provider="ollama", llm_model="qwen2.5:7b").llm_model_name == "qwen2.5:7b"
    with pytest.raises(ValueError, match="FINRAG_LLM_MODEL"):
        _ = Settings(llm_provider="openai").llm_model_name


def _fake_backends(request: httpx.Request) -> httpx.Response:
    """One fake server for all three HTTP providers, answering from the prompt's first source."""
    body = json.loads(request.content)
    if request.url.path.endswith("/v1/messages"):
        return _anthropic_ok(ANSWER)
    if request.url.path.endswith("/chat/completions"):
        assert body["messages"][0]["content"] == SYSTEM_PROMPT
        return httpx.Response(200, json={"choices": [{"message": {"content": ANSWER}}]})
    if request.url.path.endswith("/api/chat"):
        return httpx.Response(200, json={"message": {"content": ANSWER}})
    return httpx.Response(404)


@pytest.mark.parametrize("provider", ["offline", "anthropic", "openai", "ollama"])
def test_same_question_through_every_provider(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan's gate: switching FINRAG_LLM_PROVIDER is the only change."""
    monkeypatch.setenv("FINRAG_LLM_PROVIDER", provider)
    monkeypatch.setenv("FINRAG_ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("FINRAG_LLM_MODEL", "" if provider != "openai" else "local-model")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    llm = make_llm(settings, _client(_fake_backends))
    assert llm.name.startswith(provider)
    index = HybridIndex.build(load_corpus(SAMPLE).chunks, settings)
    result = Pipeline(index, llm, settings).ask("What was Northwind's net income in fiscal 2024?")
    assert "688" in result.answer
    _, cited = extract_citations(result.answer.split(". ")[0])
    assert cited
    assert result.llm == llm.name
    assert set(result.timings_ms) == {"retrieve", "generate", "check"}


def test_make_llm_defaults_to_offline() -> None:
    assert isinstance(make_llm(Settings(llm_provider="offline")), ExtractiveLLM)
