from __future__ import annotations

import pytest
from pydantic import ValidationError

from finrag.schemas import (
    CheckReport,
    Chunk,
    ClaimResult,
    NumericCheck,
    NumericStatus,
    RAGAnswer,
    RetrievedChunk,
    Verdict,
)


def _chunk(**overrides: object) -> Chunk:
    data: dict[str, object] = {
        "id": "AAPL_FY2024_10-K::item7::0001",
        "doc_id": "AAPL_FY2024_10-K",
        "company": "Apple",
        "ticker": "AAPL",
        "fiscal_year": 2024,
        "section": "7",
        "section_title": "MD&A",
        "text": "Services | 96,169 | 85,200",
    }
    data.update(overrides)
    return Chunk.model_validate(data)


def _claim(verdict: Verdict, risk: float) -> ClaimResult:
    return ClaimResult(claim="x", verdict=verdict, risk=risk)


def test_chunk_context_header_matches_plan() -> None:
    assert _chunk().context_header() == "Apple AAPL fiscal year 2024 Item 7 MD&A"
    assert _chunk(section="full", section_title="").context_header() == (
        "Apple AAPL fiscal year 2024 Full document"
    )


def test_chunk_index_text_includes_caption() -> None:
    chunk = _chunk(is_table=True, caption="(in millions)")
    assert chunk.index_text().splitlines() == [
        "Apple AAPL fiscal year 2024 Item 7 MD&A",
        "(in millions)",
        "Services | 96,169 | 85,200",
    ]


def test_chunk_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        _chunk(fiscal_yr=2024)


def test_claim_risk_must_be_a_probability() -> None:
    with pytest.raises(ValidationError):
        _claim(Verdict.SUPPORTED, 1.5)


def test_empty_report_is_faithful_and_not_flagged() -> None:
    report = CheckReport(claims=[])
    assert report.faithfulness == 1.0
    assert report.hallucination_rate == 0.0
    assert report.max_risk == 0.0
    assert report.flagged is False


def test_report_aggregates() -> None:
    report = CheckReport(
        claims=[
            _claim(Verdict.SUPPORTED, 0.1),
            _claim(Verdict.SUPPORTED, 0.2),
            _claim(Verdict.UNVERIFIABLE, 0.4),
            _claim(Verdict.CONTRADICTED, 0.9),
        ]
    )
    assert report.faithfulness == 0.5
    assert report.hallucination_rate == 0.25
    assert report.max_risk == 0.9
    assert report.flagged is True


def test_report_flags_high_risk_even_without_contradiction() -> None:
    report = CheckReport(claims=[_claim(Verdict.UNVERIFIABLE, 0.7)], risk_threshold=0.6)
    assert report.flagged is True


def test_report_round_trips_through_json() -> None:
    report = CheckReport(
        claims=[
            ClaimResult(
                claim="Services revenue was $96.2 billion in fiscal 2024.",
                cited_sources=[1],
                verdict=Verdict.SUPPORTED,
                risk=0.05,
                numeric=[
                    NumericCheck(
                        claim_text="$96.2 billion",
                        kind="currency",
                        value=96.2e9,
                        status=NumericStatus.MATCH,
                        evidence_text="96,169",
                        evidence_value=96.169e9,
                    )
                ],
            )
        ]
    )
    dumped = report.model_dump_json()
    assert '"faithfulness":1.0' in dumped
    assert CheckReport.model_validate_json(dumped) == report


def test_rag_answer_defaults() -> None:
    answer = RAGAnswer(
        question="q",
        answer="a [1].",
        sources=[RetrievedChunk(chunk=_chunk(), score=0.03, bm25_rank=1, dense_rank=2)],
    )
    assert answer.report is None
    assert answer.llm == "offline"
    assert answer.sources[0].chunk.ticker == "AAPL"
