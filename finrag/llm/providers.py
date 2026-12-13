"""LLM providers over plain httpx (no vendor SDKs), plus the offline extractive answerer.

Pick one with ``FINRAG_LLM_PROVIDER``:

- ``anthropic``: Claude Messages API (``POST /v1/messages``).
- ``openai``: any OpenAI-compatible ``/chat/completions`` endpoint (OpenAI, Groq, Together,
  vLLM, LM Studio) at ``FINRAG_OPENAI_BASE_URL``.
- ``ollama``: a local Ollama server (``POST /api/chat``).
- ``offline``: :class:`ExtractiveLLM`, which copies the best-matching source sentences and cites
  them. Deterministic, no keys, and it cannot state anything the sources don't.

HTTP providers retry 429, 5xx and network errors with exponential backoff (honouring
``retry-after``); other 4xx errors fail at once.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from finrag.config import Settings, get_settings
from finrag.generation import NO_ANSWER, PromptSource, parse_prompt
from finrag.ingest.chunker import header_rows
from finrag.retrieval.router import parse_fiscal_years, strip_years
from finrag.text import expand_abbreviations, split_sentences, tokenize

logger = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
_MAX_BACKOFF_S = 30.0


class LLMError(RuntimeError):
    """A provider failed or returned no usable answer."""


class LLMRefusal(LLMError):
    """The model declined to answer (Anthropic ``stop_reason: "refusal"``)."""


class LLM(Protocol):
    name: str

    def complete(self, system: str, prompt: str) -> str: ...


# ------------------------------------------------------------------------------------------------
# HTTP plumbing
# ------------------------------------------------------------------------------------------------


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None  # an HTTP date; fall back to exponential backoff


@dataclass
class HTTPPoster:
    """POST JSON with retries on 429 / 5xx / network errors."""

    client: httpx.Client
    max_retries: int
    sleep: Callable[[float], None] = time.sleep

    def post(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            last = attempt == self.max_retries
            try:
                response = self.client.post(url, json=payload, headers=headers)
            except httpx.TransportError as exc:
                if last:
                    raise LLMError(f"POST {url} failed: {exc}") from exc
                delay = min(2.0**attempt, _MAX_BACKOFF_S)
                logger.warning("%s (attempt %d); retrying in %.0fs", exc, attempt + 1, delay)
                self.sleep(delay)
                continue
            status = response.status_code
            if status < 400:
                data: dict[str, Any] = response.json()
                return data
            if (status == 429 or status >= 500) and not last:
                delay = min(_retry_after(response) or 2.0**attempt, _MAX_BACKOFF_S)
                logger.warning("HTTP %d from %s; retrying in %.0fs", status, url, delay)
                self.sleep(delay)
                continue
            raise LLMError(f"HTTP {status} from {url}: {response.text[:500]}")
        raise AssertionError("unreachable")  # pragma: no cover


def _client(settings: Settings) -> httpx.Client:
    return httpx.Client(timeout=settings.llm_timeout_s)


# ------------------------------------------------------------------------------------------------
# Providers
# ------------------------------------------------------------------------------------------------


class AnthropicLLM:
    """Claude via the Messages API. Thinking stays on (current models can't disable it), so
    ``anthropic_max_tokens`` leaves room for it; sampling parameters are never sent."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None, **kw: Any) -> None:
        if settings.anthropic_api_key is None:
            raise LLMError("Set FINRAG_ANTHROPIC_API_KEY (or ANTHROPIC_API_KEY) for anthropic")
        self.settings = settings
        self.model = settings.llm_model_name
        self.name = f"anthropic:{self.model}"
        self._http = HTTPPoster(client or _client(settings), settings.llm_max_retries, **kw)

    def complete(self, system: str, prompt: str) -> str:
        s = self.settings
        assert s.anthropic_api_key is not None
        headers = {
            "x-api-key": s.anthropic_api_key.get_secret_value(),
            "anthropic-version": s.anthropic_version,
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": s.anthropic_max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": s.anthropic_effort},
        }
        if s.anthropic_fallbacks:
            headers["anthropic-beta"] = FALLBACK_BETA
            payload["fallbacks"] = "default"
        data = self._http.post(f"{s.anthropic_base_url.rstrip('/')}/v1/messages", payload, headers)
        stop = data.get("stop_reason")
        if stop == "refusal":
            details = data.get("stop_details") or {}
            raise LLMRefusal(f"Claude declined to answer (category: {details.get('category')})")
        text = "".join(
            b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"
        )
        if not text.strip():
            hint = " Raise FINRAG_ANTHROPIC_MAX_TOKENS." if stop == "max_tokens" else ""
            raise LLMError(f"Claude returned no text (stop_reason={stop}).{hint}")
        return text.strip()


class OpenAICompatibleLLM:
    def __init__(self, settings: Settings, client: httpx.Client | None = None, **kw: Any) -> None:
        self.settings = settings
        self.model = settings.llm_model_name
        self.name = f"openai:{self.model}"
        self._http = HTTPPoster(client or _client(settings), settings.llm_max_retries, **kw)

    def complete(self, system: str, prompt: str) -> str:
        s = self.settings
        headers = {}
        if s.openai_api_key is not None:  # local servers (vLLM, LM Studio) often need none
            headers["Authorization"] = f"Bearer {s.openai_api_key.get_secret_value()}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": s.llm_temperature,
            "max_tokens": s.llm_max_tokens,
        }
        data = self._http.post(
            f"{s.openai_base_url.rstrip('/')}/chat/completions", payload, headers
        )
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected chat/completions response: {str(data)[:300]}") from exc
        if not text.strip():
            raise LLMError("The model returned an empty answer")
        return str(text).strip()


class OllamaLLM:
    def __init__(self, settings: Settings, client: httpx.Client | None = None, **kw: Any) -> None:
        self.settings = settings
        self.model = settings.llm_model_name
        self.name = f"ollama:{self.model}"
        self._http = HTTPPoster(client or _client(settings), settings.llm_max_retries, **kw)

    def complete(self, system: str, prompt: str) -> str:
        s = self.settings
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {"temperature": s.llm_temperature, "num_predict": s.llm_max_tokens},
        }
        data = self._http.post(f"{s.ollama_base_url.rstrip('/')}/api/chat", payload, {})
        text = str((data.get("message") or {}).get("content") or "")
        if not text.strip():
            raise LLMError(f"Unexpected Ollama response: {str(data)[:300]}")
        return text.strip()


# ------------------------------------------------------------------------------------------------
# Offline extractive answerer
# ------------------------------------------------------------------------------------------------

# Words that say what kind of answer is wanted, not what it is about: "how fast did X change?".
_QUESTION_WORDS = {"how", "many", "much", "what", "which", "when", "where", "who", "why",
                   "did", "does", "do", "was", "were", "is", "are", "has", "have", "had",
                   "change", "changed", "grow", "compare", "compared", "differ", "trend",
                   "describe", "report", "reported", "say", "says", "tell", "fast", "quickly",
                   "big", "large", "high", "low", "size"}  # fmt: skip
# Words that say when: years are handled separately, as a bonus.
_WHEN = {"fiscal", "year", "fy", "quarter", "end", "beginning", "start"}
_QUANTITY_Q = re.compile(r"\b(how (much|many)|what (was|were|is|are)|amount|total|rate)\b", re.I)
_HOW_MANY = re.compile(r"\bhow many ([a-z][a-z\-]+)", re.I)
_NUMBER = re.compile(r"^\d[\d.]*$")
_DIGIT = re.compile(r"\d")
_CONTEXT_WEIGHT = 0.5  # a table row's header / caption words count half


@dataclass(frozen=True)
class _Candidate:
    source: PromptSource
    order: int  # position within the source
    text: str  # what gets copied into the answer
    terms: frozenset[str]  # its own words
    context: frozenset[str] = frozenset()  # table header and caption words


def _terms(text: str) -> set[str]:
    return set(tokenize(text, drop_stopwords=True, stem_words=True))


def _render_row(row: str, columns: list[str] | None) -> str:
    """Row + column labels → prose-like text.

    'Services | 1,707 | 1,505' + columns ['2024', '2023'] → 'Services: 1,707 (2024); 1,505 (2023)'
    """
    cells = [c.strip() for c in row.split(" | ")]
    label, values = cells[0], cells[1:]
    if columns and len(columns) in (len(values), len(values) + 1):
        columns = columns[-len(values) :]
        parts = [f"{v} ({c})" for v, c in zip(values, columns, strict=True) if v]
    else:
        parts = [v for v in values if v]
    return f"{label}: {'; '.join(parts)}" if parts else label


def _candidates(source: PromptSource) -> list[_Candidate]:
    if source.is_table:
        rows = [r for r in source.text.split("\n") if r.strip()]
        head = header_rows(rows)
        multi = [h for h in head if " | " in h]
        columns = [c.strip() for c in multi[-1].split(" | ")] if multi else None
        context = frozenset(_terms(" ".join([source.caption or "", *head])))
        out = []
        for i, row in enumerate(rows[len(head) :]):
            if " | " in row:
                text = _render_row(row, columns)
                out.append(_Candidate(source, i, text, frozenset(_terms(text)), context))
        return out
    return [
        _Candidate(source, i, s.strip(), frozenset(_terms(s)))
        for i, s in enumerate(split_sentences(source.text))
        if len(s.strip()) > 20
    ]


def _counts(text: str, noun: str) -> bool:
    """True if a number comes within three words before ``noun`` ("36,000 full-time employees")."""
    tokens = tokenize(text, stem_words=True)
    return any(_NUMBER.match(tok) and noun in tokens[i + 1 : i + 4] for i, tok in enumerate(tokens))


def _cite(text: str, n: int) -> str:
    text = text.rstrip()
    if text and text[-1] in ".!?":
        return f"{text[:-1]} [{n}]{text[-1]}"
    return f"{text} [{n}]."


def _key(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


class ExtractiveLLM:
    """Answers by copying the source sentences (or table rows) that best cover the question.

    Each topic word of the question is weighted by its rarity among the candidate sentences
    (IDF); a candidate's score is the share of that weight it covers, plus small bonuses (it
    holds a number for a "how much" question, a count right before the noun of a "how many"
    question, the asked year). Below ``min_coverage`` it answers :data:`NO_ANSWER` rather than
    guess. It picks at most ``max_sentences`` and at most one row per table.
    """

    name = "offline:extractive"

    def __init__(self, max_sentences: int = 3, min_coverage: float = 0.5) -> None:
        self.max_sentences = max_sentences
        self.min_coverage = min_coverage

    def complete(self, system: str, prompt: str) -> str:
        question, sources = parse_prompt(prompt)
        cands = [c for s in sources for c in _candidates(s)]
        # Years ("FY24", "fiscal 2023") say when, not what: a small bonus below, not coverage.
        years = {str(y) for y in parse_fiscal_years(question)}
        words = tokenize(expand_abbreviations(strip_years(question)), drop_stopwords=True)
        q_words = [w for w in words if w not in _QUESTION_WORDS]
        # The company's own name and ticker say who, not what: every source is about them.
        names = set().union(*(_terms(f"{s.ticker} {s.company or ''}") for s in sources))
        q_terms = set(tokenize(" ".join(q_words), stem_words=True)) - names - _WHEN
        if not cands or not q_terms:
            return NO_ANSWER
        n = len(cands)
        # IDF over the candidates. A term no candidate contains gets the largest weight, so a
        # question about something the sources never mention scores low everywhere.
        df = {t: sum(t in c.terms or t in c.context for c in cands) for t in q_terms}
        weight = {t: math.log((n + 1) / (d + 0.5)) for t, d in df.items()}
        total = sum(weight.values())
        quantity = bool(_QUANTITY_Q.search(question))
        how_many = _HOW_MANY.search(question)
        noun = tokenize(how_many.group(1), stem_words=True)[0] if how_many else None

        def score(c: _Candidate) -> float:
            got = sum(
                w * (1.0 if t in c.terms else _CONTEXT_WEIGHT if t in c.context else 0.0)
                for t, w in weight.items()
            )
            if not got:
                return 0.0
            s = got / total
            if quantity and _DIGIT.search(c.text):
                s += 0.1
            if noun and _counts(c.text, noun):
                s += 0.15
            if years & c.terms:
                s += 0.05
            return s + 0.02 / c.source.n  # tie-break toward higher-ranked sources

        scores = {id(c): score(c) for c in cands}
        ranked = sorted(cands, key=lambda c: (-scores[id(c)], c.source.n, c.order))
        best = scores[id(ranked[0])]
        if best < self.min_coverage:
            return NO_ANSWER
        picked: list[_Candidate] = []
        tables_used: set[int] = set()
        for c in ranked:
            if scores[id(c)] < 0.85 * best:
                break
            key = _key(c.text)
            if any(key in _key(p.text) or _key(p.text) in key for p in picked):
                continue  # the same sentence from an overlapping chunk
            if c.source.is_table and c.source.n in tables_used:
                continue
            if c.source.is_table:
                tables_used.add(c.source.n)
            picked.append(c)
            if len(picked) == self.max_sentences:
                break
        return " ".join(_cite(c.text, c.source.n) for c in picked)


# ------------------------------------------------------------------------------------------------


def make_llm(settings: Settings | None = None, client: httpx.Client | None = None) -> LLM:
    s = settings or get_settings()
    if s.llm_provider == "anthropic":
        return AnthropicLLM(s, client)
    if s.llm_provider == "openai":
        return OpenAICompatibleLLM(s, client)
    if s.llm_provider == "ollama":
        return OllamaLLM(s, client)
    return ExtractiveLLM()
