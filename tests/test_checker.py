"""The checker end to end on the sample corpus, the pipeline's check step and `finrag check`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from finrag.cli import main
from finrag.config import Settings
from finrag.generation import generate
from finrag.hallucination.checker import Checker, RiskWeights, features
from finrag.hallucination.evidence import chunks_from_json, context_sentences
from finrag.ingest.loader import load_corpus
from finrag.llm.providers import ExtractiveLLM
from finrag.pipeline import Pipeline
from finrag.retrieval.index import HybridIndex
from finrag.schemas import Chunk, Claim, ClaimResult, RetrievedChunk, Verdict

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"
FUEL_Q = "What was Bluefin's fuel expense in 2024?"


@pytest.fixture(scope="module")
def index() -> HybridIndex:
    return HybridIndex.build(load_corpus(SAMPLE).chunks, Settings())


@pytest.fixture(scope="module")
def checker() -> Checker:
    return Checker(Settings())


def _verdicts(checker: Checker, index: HybridIndex, question: str, answer: str) -> list[Verdict]:
    return [c.verdict for c in checker.check(answer, index.search(question)).claims]


@pytest.mark.parametrize(
    ("answer", "verdict"),
    [
        ("Bluefin's fuel expense was $455 million in 2024 [1].", Verdict.SUPPORTED),
        ("Bluefin's fuel expense was $482 million in 2024 [1].", Verdict.CONTRADICTED),  # number
        ("Bluefin's fuel expense was $455 billion in 2024 [1].", Verdict.CONTRADICTED),  # scale
        ("Bluefin's fuel expense was $512 million in 2024 [1].", Verdict.CONTRADICTED),  # period
        ("Bluefin's fuel expense increased to $455 million from $512 million [1].",
         Verdict.CONTRADICTED),  # direction
        ("Bluefin opened a fuel depot on the Moon in 2024 [1].", Verdict.UNVERIFIABLE),
    ],
)  # fmt: skip
def test_hand_made_answers(
    checker: Checker, index: HybridIndex, answer: str, verdict: Verdict
) -> None:
    assert _verdicts(checker, index, FUEL_Q, answer) == [verdict]


def test_wrong_number_answer_is_flagged(checker: Checker, index: HybridIndex) -> None:
    """The plan's gate: a hand-made wrong-number answer gets flagged."""
    answer = (
        "Bluefin's fuel expense was $455 million in 2024 [1]. "
        "Bluefin's fuel expense was $610 million in 2023 [1]."
    )
    report = checker.check(answer, index.search(FUEL_Q))
    assert [c.verdict for c in report.claims] == [Verdict.SUPPORTED, Verdict.CONTRADICTED]
    assert report.flagged and report.hallucination_rate == 0.5 and report.max_risk > 0.8
    assert report.claims[0].risk < 0.5


@pytest.mark.parametrize(
    "question",
    [
        "What was Northwind's diluted EPS in FY24?",
        "How did Bluefin's operating margin change?",
        FUEL_Q,
        "How much did Northwind spend on R&D in fiscal 2024?",
    ],
)
def test_extractive_answers_check_out(checker: Checker, index: HybridIndex, question: str) -> None:
    sources = index.search(question)
    report = checker.check(generate(question, sources, ExtractiveLLM()), sources)
    assert report.claims and not report.flagged
    assert all(c.verdict == Verdict.SUPPORTED for c in report.claims)


def test_citing_a_chunk_with_the_same_words_but_other_numbers_is_bad(checker: Checker) -> None:
    def chunk(n: int, text: str) -> Chunk:
        return Chunk(id=f"X_FY2024_10-K::item2::000{n}", doc_id="X_FY2024_10-K",
                     company="X", ticker="X", fiscal_year=2024, section="2", is_table=True,
                     text=text)  # fmt: skip

    context = [chunk(1, "Office space: 31,028; 9,160"), chunk(2, "Office space: 12,400; 3,100")]
    result = checker.check_claims(
        [Claim(text="Office space: 31,028; 9,160", cited_sources=[2])], context
    ).claims[0]
    assert result.citation_ok is False
    assert result.verdict != Verdict.SUPPORTED


def test_citation_checks(checker: Checker, index: HybridIndex) -> None:
    sources = index.search(FUEL_Q)
    texts = [r.chunk.text for r in sources]
    right = next(n for n, t in enumerate(texts, 1) if "$455 million" in t)
    wrong = next(n for n, t in enumerate(texts, 1) if "455" not in t)
    claim = "Bluefin's fuel expense was $455 million in 2024"
    report = checker.check(f"{claim} [{right}]. {claim} [{wrong}]. {claim}. {claim} [9].", sources)
    assert [c.citation_ok for c in report.claims] == [True, False, False, False]
    assert report.claims[0].verdict == Verdict.SUPPORTED
    assert report.claims[1].verdict == Verdict.UNVERIFIABLE  # right fact, wrong source


def test_evidence_is_aligned(checker: Checker, index: HybridIndex) -> None:
    report = checker.check(
        "Bluefin's fuel expense was $455 million in 2024 [1].", index.search(FUEL_Q)
    )
    evidence = report.claims[0].evidence
    assert 1 <= len(evidence) <= 4
    assert any("455" in e.text for e in evidence)
    assert evidence == sorted(evidence, key=lambda e: -e.score)


def test_table_rows_become_scaled_sentences(index: HybridIndex) -> None:
    sentences = context_sentences(index.search(FUEL_Q))
    fuel = next(s for s in sentences if s.text.startswith("Fuel: "))
    assert fuel.is_table and fuel.scale == 1e6
    assert fuel.premise.startswith("Bluefin Freight Corp. (BLFN) | Operating expenses")


def test_signals_can_be_switched_off(index: HybridIndex) -> None:
    numeric_only = Checker(Settings(), signals=("numeric",))
    result = numeric_only.check("Bluefin's fuel expense was $455 million in 2024 [1].",
                                index.search(FUEL_Q)).claims[0]  # fmt: skip
    assert result.verdict == Verdict.SUPPORTED
    assert result.nli_entail is None and result.citation_ok is None
    with pytest.raises(ValueError):
        Checker(Settings(), signals=("numeric", "vibes"))


def test_a_pronoun_subject_leaves_the_number_unverifiable(
    checker: Checker, index: HybridIndex
) -> None:
    """Known limit: "It was $610 million" has no subject to match on, so the number is absent
    rather than wrong. FINRAG_CLAIM_DECOMPOSITION has the LLM repeat the subject."""
    answer = "Bluefin's fuel expense was $455 million in 2024 [1]. It was $610 million in 2023 [1]."
    assert _verdicts(checker, index, FUEL_Q, answer)[1] == Verdict.UNVERIFIABLE


def test_risk_weights_are_monotone() -> None:
    base = ClaimResult(claim="x", verdict=Verdict.SUPPORTED, risk=0.0, nli_entail=1.0,
                       nli_contradict=0.0, citation_ok=True)  # fmt: skip
    weights = RiskWeights()
    low = weights.risk(features(base))
    bad_citation = weights.risk(features(base.model_copy(update={"citation_ok": False})))
    contradicted = weights.risk(features(base.model_copy(update={"nli_contradict": 1.0})))
    assert low < 0.1 < bad_citation < contradicted


def test_empty_answer_report() -> None:
    report = Checker(Settings()).check("The filings provided do not contain this.", [])
    assert report.claims == [] and report.faithfulness == 1.0 and not report.flagged


def test_judge_needs_a_real_llm() -> None:
    checker = Checker.from_settings(Settings(use_llm_judge=True, claim_decomposition=True))
    assert checker.judge is None and checker.decomposer is None


def test_chunks_from_json_formats(index: HybridIndex) -> None:
    sources = index.search(FUEL_Q)[:2]
    as_answer = {"answer": "x", "sources": [r.model_dump(mode="json") for r in sources]}
    as_chunks = [r.chunk.model_dump(mode="json") for r in sources]
    assert chunks_from_json(as_answer) == chunks_from_json(as_chunks) == [r.chunk for r in sources]
    plain = chunks_from_json(["Fuel expense was $455 million."])
    assert plain[0].text == "Fuel expense was $455 million." and plain[0].fiscal_year == 0
    with pytest.raises(ValueError):
        chunks_from_json({"nope": 1})


def test_plain_text_context_still_checks_numbers() -> None:
    context = chunks_from_json(["Fuel expense decreased to $455 million from $512 million."])
    report = Checker(Settings()).check("Fuel expense was $482 million [1].", context)
    assert report.claims[0].verdict == Verdict.CONTRADICTED


def test_pipeline_checks_its_answers(index: HybridIndex) -> None:
    settings = Settings()
    result = Pipeline(index, ExtractiveLLM(), settings).ask(FUEL_Q)
    assert result.report is not None and result.report.claims
    assert "check" in result.timings_ms
    unanswerable = Pipeline(index, ExtractiveLLM(), settings).ask("Who is Northwind's CEO?")
    assert unanswerable.report is not None and unanswerable.report.claims == []
    assert Pipeline(index, ExtractiveLLM(), settings).ask(FUEL_Q, check=False).report is None


# --- CLI -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("idx")
    chunks, out = tmp / "chunks.jsonl", tmp / "index"
    assert main(["ingest", str(SAMPLE), "--out", str(chunks)]) == 0
    assert main(["index", "--chunks", str(chunks), "--out", str(out)]) == 0
    return out


def test_cli_check_flags_a_wrong_number(built: Path, capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    answer = "Bluefin's fuel expense was $482 million in 2024 [1]."
    args = ["check", answer, "--question", FUEL_Q, "--index", str(built)]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "contradicted" in out and "FLAGGED" in out and "482" in out
    assert main([*args, "--fail-on-flag"]) == 2
    capsys.readouterr()
    assert main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["flagged"] and report["claims"][0]["verdict"] == "contradicted"


def test_cli_check_from_ask_json(
    built: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert main(["ask", FUEL_Q, "--index", str(built), "--json"]) == 0
    saved = tmp_path / "answer.json"
    saved.write_text(capsys.readouterr().out, encoding="utf-8")
    assert main(["check", "--from-json", str(saved), "--fail-on-flag"]) == 0
    assert "supported" in capsys.readouterr().out


def test_cli_check_with_context_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ctx = tmp_path / "ctx.json"
    ctx.write_text(json.dumps(["Margin was 41.2% in fiscal 2024."]), encoding="utf-8")
    assert main(["check", "Margin was 41.2% in fiscal 2024 [1].", "--context", str(ctx)]) == 0
    assert "supported" in capsys.readouterr().out
    assert main(["check", "--context", str(ctx)]) == 1  # no answer


def test_cli_ask_prints_the_check(built: Path, capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert main(["ask", FUEL_Q, "--index", str(built)]) == 0
    assert "Check:" in capsys.readouterr().out
    assert main(["ask", FUEL_Q, "--index", str(built), "--no-check"]) == 0
    assert "Check:" not in capsys.readouterr().out


def test_retrieved_chunk_context_is_accepted(index: HybridIndex) -> None:
    sources = index.search(FUEL_Q)
    plain = [r.chunk for r in sources]
    answer = "Bluefin's fuel expense was $455 million in 2024 [1]."
    a = Checker(Settings()).check(answer, sources)
    b = Checker(Settings()).check(answer, plain)
    assert a == b and isinstance(sources[0], RetrievedChunk)
