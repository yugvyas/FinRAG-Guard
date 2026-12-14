"""Pydantic models shared across ingestion, retrieval, generation, checking and the API."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------------------------
# Ingestion
# --------------------------------------------------------------------------------------------


class FilingMeta(_Model):
    """The ``.meta.json`` sidecar saved next to each downloaded filing."""

    company: str
    ticker: str
    fiscal_year: int
    form: str = "10-K"
    cik: int | None = None
    filing_date: date | None = None
    report_date: date | None = Field(default=None, description="Fiscal period end.")
    accession_number: str | None = None
    source_url: str | None = None

    @property
    def doc_id(self) -> str:
        """e.g. 'AAPL_FY2024_10-K', which is also the file stem on disk."""
        return f"{self.ticker}_FY{self.fiscal_year}_{self.form}"


class TextBlock(_Model):
    """A paragraph, or a table rendered as pipe-separated rows, in document order."""

    kind: Literal["text", "table"]
    text: str = Field(description="Paragraph text, or table rows joined by newlines.")

    @property
    def rows(self) -> list[str]:
        return self.text.split("\n") if self.kind == "table" else [self.text]


class Section(_Model):
    """One 10-K Item (or the whole document when Item headings can't be found)."""

    item: str = Field(description="'1', '1A', '7', ... or 'full'.")
    title: str = ""
    blocks: list[TextBlock] = Field(default_factory=list)

    @property
    def char_count(self) -> int:
        return sum(len(b.text) for b in self.blocks)


# --------------------------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------------------------


class Chunk(_Model):
    """One indexed piece of a filing: a prose window or a whole (or row-split) table."""

    id: str = Field(description="Stable id, e.g. 'AAPL_FY2024_10-K::item7::0012'.")
    doc_id: str = Field(description="Filing id, e.g. 'AAPL_FY2024_10-K'.")
    company: str
    ticker: str
    fiscal_year: int
    form: str = "10-K"
    section: str = Field(description="Item code, e.g. '7', '1A', or 'full' when unsplit.")
    section_title: str = ""
    is_table: bool = False
    caption: str | None = Field(
        default=None, description="Units line above a table, e.g. 'in millions'."
    )
    text: str

    def context_header(self) -> str:
        """Prefix used at indexing time, e.g. 'Apple AAPL fiscal year 2024 Item 7 MD&A'."""
        item = f"Item {self.section}" if self.section != "full" else "Full document"
        parts = [self.company, self.ticker, f"fiscal year {self.fiscal_year}", item]
        if self.section_title:
            parts.append(self.section_title)
        return " ".join(parts)

    def index_text(self) -> str:
        """Text that gets embedded and BM25-indexed: header, caption, then the body."""
        pieces = [self.context_header()]
        if self.caption:
            pieces.append(self.caption)
        pieces.append(self.text)
        return "\n".join(pieces)


class RetrievedChunk(_Model):
    """A chunk with the scores and ranks that got it retrieved (ranks are 1-based)."""

    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None


# --------------------------------------------------------------------------------------------
# Hallucination checker
# --------------------------------------------------------------------------------------------


class Verdict(StrEnum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNVERIFIABLE = "unverifiable"


class Claim(_Model):
    """One checkable statement from an answer, with the sources it cites."""

    text: str = Field(description="The claim with its [n] markers removed.")
    cited_sources: list[int] = Field(default_factory=list)
    sentence: int = Field(default=0, description="Index of the answer sentence it came from.")


class ContextSentence(_Model):
    """One sentence (or rendered table row) of a context chunk: the unit evidence is made of."""

    text: str
    chunk_id: str
    source_index: int = Field(description="The [n] number of its chunk (1-based).")
    fiscal_year: int | None = None
    scale: float | None = Field(
        default=None, description="Multiplier from a table caption: 1e6 for 'in millions'."
    )
    is_table: bool = False
    company: str = ""
    ticker: str = ""
    caption: str | None = None

    @property
    def premise(self) -> str:
        """What NLI and BM25 read: who said it, the table caption, then the sentence."""
        who = f"{self.company} ({self.ticker})" if self.ticker else self.company
        parts = [p for p in (who, (self.caption or "").rstrip(" :")) if p]
        return f"{' | '.join(parts)}: {self.text}" if parts else self.text


class NumericStatus(StrEnum):
    MATCH = "match"
    MISMATCH = "mismatch"
    ABSENT = "absent"


class NumericCheck(_Model):
    """Result of checking one quantity in a claim against the evidence."""

    claim_text: str = Field(
        description="The quantity as written in the claim, e.g. '$1.2 billion'."
    )
    kind: str = Field(description="currency | percent | bps | per_share | count")
    value: float = Field(description="Normalised to base units (1.2e9 for '$1.2 billion').")
    status: NumericStatus
    evidence_text: str | None = None
    evidence_value: float | None = None


class NumericReport(_Model):
    """Signal A for one claim: every quantity checked, plus the direction and period checks."""

    checks: list[NumericCheck] = Field(default_factory=list)
    direction_mismatch: bool = False
    period_mismatch: bool = False
    reasons: list[str] = Field(default_factory=list)

    @property
    def has_mismatch(self) -> bool:
        return any(c.status == NumericStatus.MISMATCH for c in self.checks)

    @property
    def all_match(self) -> bool:
        """True when every quantity was found (and vacuously when there are none)."""
        return all(c.status == NumericStatus.MATCH for c in self.checks)

    @property
    def absent_share(self) -> float:
        if not self.checks:
            return 0.0
        return sum(c.status == NumericStatus.ABSENT for c in self.checks) / len(self.checks)


class JudgeVerdict(_Model):
    """Signal D: the LLM judge's answer, after its quote was checked against the context."""

    verdict: Verdict
    evidence_quote: str | None = None
    reason: str = ""
    quote_found: bool = False


class Evidence(_Model):
    """One evidence sentence (or table row) aligned to a claim."""

    chunk_id: str
    source_index: int | None = Field(default=None, description="The [n] number of its source.")
    text: str
    score: float = 0.0


class ClaimResult(_Model):
    """Everything the checker found out about one atomic claim."""

    claim: str
    cited_sources: list[int] = Field(default_factory=list)
    sentence: int = Field(default=0, description="Index of the answer sentence it came from.")
    verdict: Verdict
    risk: float = Field(ge=0.0, le=1.0)
    evidence: list[Evidence] = Field(default_factory=list)
    numeric: list[NumericCheck] = Field(default_factory=list)
    direction_mismatch: bool = False
    period_mismatch: bool = False
    nli_entail: float | None = Field(default=None, ge=0.0, le=1.0)
    nli_contradict: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_ok: bool | None = None
    judge_verdict: Verdict | None = None
    judge_reason: str | None = None
    reasons: list[str] = Field(default_factory=list)


class CheckReport(_Model):
    """Per-claim results plus answer-level aggregates."""

    # The aggregates are serialised, so ignore them (rather than reject them) when a dumped
    # report is validated again, e.g. by an API client.
    model_config = ConfigDict(extra="ignore")

    claims: list[ClaimResult] = Field(default_factory=list)
    risk_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def faithfulness(self) -> float:
        """Share of claims that are supported. 1.0 for an answer with no factual claims."""
        if not self.claims:
            return 1.0
        return sum(c.verdict == Verdict.SUPPORTED for c in self.claims) / len(self.claims)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def hallucination_rate(self) -> float:
        """Share of claims that are contradicted."""
        if not self.claims:
            return 0.0
        return sum(c.verdict == Verdict.CONTRADICTED for c in self.claims) / len(self.claims)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def max_risk(self) -> float:
        return max((c.risk for c in self.claims), default=0.0)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def flagged(self) -> bool:
        """True if any claim is contradicted or riskier than the threshold."""
        return any(c.verdict == Verdict.CONTRADICTED for c in self.claims) or (
            self.max_risk >= self.risk_threshold
        )


# --------------------------------------------------------------------------------------------
# End-to-end answer
# --------------------------------------------------------------------------------------------


class RAGAnswer(_Model):
    """What the pipeline returns for a question."""

    question: str
    answer: str
    sources: list[RetrievedChunk] = Field(default_factory=list)
    report: CheckReport | None = None
    llm: str = Field(default="offline", description="Provider and model that wrote the answer.")
    timings_ms: dict[str, float] = Field(default_factory=dict)


# --------------------------------------------------------------------------------------------
# HTTP API (finrag/api) and its clients (the Streamlit UI)
# --------------------------------------------------------------------------------------------


class Injection(_Model):
    """A fact made wrong on purpose (the UI's "inject a hallucination" button)."""

    kind: str = Field(description="number_change | scale_swap | period_swap | direction_flip")
    sentence: int = Field(description="Index of the corrupted answer sentence.")
    original: str
    corrupted: str
    answer: str = Field(description="The whole answer with the corrupted sentence in place.")


class QueryRequest(_Model):
    question: str = Field(min_length=1, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=20, description="Chunks to retrieve.")
    tickers: list[str] | None = Field(default=None, description="Hard filter; overrides routing.")
    fiscal_years: list[int] | None = None
    check: bool = True
    provider: Literal["offline", "anthropic", "openai", "ollama"] | None = Field(
        default=None, description="LLM provider for this request (default: the server's)."
    )
    model: str | None = Field(default=None, max_length=200)
    signals: list[Literal["numeric", "nli", "citation", "judge"]] | None = Field(
        default=None, description="Checker signals to run (default: all that are configured)."
    )


class CheckRequest(_Model):
    """An answer to audit, with its context: passages (in [n] order), or a question whose
    retrieved chunks become the context."""

    answer: str = Field(min_length=1, max_length=20_000)
    context: list[str] | list[Chunk] | None = None
    question: str | None = Field(default=None, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=20)
    tickers: list[str] | None = None
    signals: list[Literal["numeric", "nli", "citation", "judge"]] | None = None


class CheckResponse(_Model):
    report: CheckReport
    sources: list[RetrievedChunk] = Field(
        default_factory=list, description="The context that was checked against, in [n] order."
    )
    timings_ms: dict[str, float] = Field(default_factory=dict)


class IngestResponse(_Model):
    filings: list[str] = Field(description="Doc ids parsed in this request.")
    chunks_added: int
    total_chunks: int
    saved: bool = Field(description="False when the index directory isn't writable.")
    timings_ms: dict[str, float] = Field(default_factory=dict)


class HealthResponse(_Model):
    status: Literal["ok"] = "ok"
    chunks: int
    filings: int
    tickers: list[str]
    fiscal_years: list[int]
    index_source: str = Field(description="Where the index came from: its directory, or 'sample'.")
    llm: str
    offline: bool


class StageLatency(_Model):
    count: int
    p50_ms: float
    p95_ms: float


class MetricsResponse(_Model):
    requests: dict[str, int] = Field(description="Requests per endpoint.")
    errors: dict[str, int] = Field(description="4xx/5xx responses per endpoint.")
    latency: dict[str, StageLatency] = Field(description="Per request and per pipeline stage.")
    uptime_s: float


# --------------------------------------------------------------------------------------------
# Evaluation benchmark
# --------------------------------------------------------------------------------------------


class BenchmarkItem(_Model):
    """One labelled claim: a real filing sentence, a paraphrase, or a controlled corruption."""

    id: str
    split: Literal["dev", "test"]
    ticker: str
    section: str = Field(description="Item code of the source chunk.")
    kind: Literal["prose", "table"]
    claim: str
    cited_sources: list[int] = Field(description="The claim's [n] citations into the context.")
    label: Literal["supported", "hallucinated"]
    perturbation: str = Field(
        description="none | paraphrase | number_change | scale_swap | period_swap | "
        "entity_swap | direction_flip | fabrication | wrong_citation"
    )
    context_chunk_ids: list[str] = Field(description="The context, in [n] order.")
    source_chunk_id: str
    source_sentence: str
