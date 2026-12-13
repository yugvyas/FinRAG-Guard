from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from finrag.config import Settings
from finrag.ingest.loader import load_corpus
from finrag.retrieval.index import HybridIndex
from finrag.schemas import Chunk

ROOT = Path(__file__).resolve().parent.parent


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "retrieval_eval", ROOT / "eval" / "retrieval_eval.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["retrieval_eval"] = module
    spec.loader.exec_module(module)
    return module


ev = _load_script()


def _q(evidence: tuple[str, ...], ticker: str = "NWRB", kind: str = "number") -> object:
    return ev.Question(
        id="t1", question="?", ticker=ticker, fiscal_year=2024, kind=kind, evidence=evidence
    )


def _chunk(text: str, ticker: str = "NWRB") -> Chunk:
    return Chunk(
        id=f"{ticker}_FY2024_10-K::item7::0000",
        doc_id=f"{ticker}_FY2024_10-K",
        company="X",
        ticker=ticker,
        fiscal_year=2024,
        section="7",
        section_title="MD&A",
        text=text,
    )


# --- the committed question set -------------------------------------------------------------


def test_question_file_is_well_formed() -> None:
    questions = ev.load_questions()
    assert len(questions) == 50
    assert len({q.id for q in questions}) == 50
    assert {q.kind for q in questions} <= {"table", "number", "fact", "unnamed"}
    for q in questions:
        assert q.evidence and all(e.strip() for e in q.evidence), q.id
        assert q.question.endswith("?"), q.id


# --- hit rule and metrics --------------------------------------------------------------------


def test_hit_needs_right_company_and_any_evidence_phrase() -> None:
    q = _q(("net income of $688 million", "Net income | 688"))
    assert ev.is_hit(_chunk("Year | 2024\nNet income | 688 | 590"), q)
    assert ev.is_hit(_chunk("reported net income of\n$688 million in fiscal 2024"), q)  # whitespace
    assert not ev.is_hit(_chunk("Net income | 688", ticker="BLFN"), q)
    assert not ev.is_hit(_chunk("Net income | 590"), q)


def test_ndcg() -> None:
    assert ev.ndcg([True, False, False], n_relevant=1) == pytest.approx(1.0)
    assert ev.ndcg([False, True], n_relevant=1) == pytest.approx(1 / 1.5849625, rel=1e-6)
    assert ev.ndcg([False] * 6, n_relevant=2) == 0.0
    # Two relevant chunks exist but only one was found, at rank 1.
    assert ev.ndcg([True, False], n_relevant=2) == pytest.approx(1 / (1 + 1 / 1.5849625))


def test_score_run() -> None:
    hits = [[True], [False, False, True], [False] * 6, [False, True]]
    m = ev.score_run(hits, [1, 1, 1, 1])
    assert m["recall@1"] == 0.25
    assert m["recall@3"] == 0.75
    assert m["recall@6"] == 0.75
    assert m["mrr@6"] == pytest.approx((1 + 1 / 3 + 0 + 1 / 2) / 4)


# --- end to end on the sample corpus ---------------------------------------------------------


# (ticker, kind, question, evidence)
SAMPLE_QUESTIONS = [
    ("NWRB", "number", "How much did Northwind's services revenue grow in fiscal 2024?",
     ["Services revenue grew 13.4%"]),
    ("NWRB", "table", "What was Northwind's diluted EPS in fiscal 2024?", ["3.44"]),
    ("BLFN", "number", "How much did Bluefin spend on fuel in 2024?", ["455"]),
    ("BLFN", "unnamed", "Which company's operating margin fell 210 bps to 6.1%?",
     ["down 210 bps"]),
]  # fmt: skip


@pytest.fixture(scope="module")
def sample_index() -> HybridIndex:
    return HybridIndex.build(load_corpus(ROOT / "data" / "sample").chunks, Settings())


def test_evaluate_and_render(sample_index: HybridIndex, tmp_path: Path) -> None:
    path = tmp_path / "q.jsonl"
    rows = [
        {"id": f"s{i}", "question": q, "ticker": t, "fiscal_year": 2024, "kind": k, "evidence": e}
        for i, (t, k, q, e) in enumerate(SAMPLE_QUESTIONS)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    questions = ev.load_questions(path)
    systems = ev.evaluate(sample_index, questions, rerank=False)
    assert "skipped" in systems["hybrid+rerank"]
    for label in ("bm25", "dense", "hybrid"):
        m = systems[label]["metrics"]
        assert 0.0 <= m["recall@1"] <= m["recall@3"] <= m["recall@6"] <= 1.0
    assert systems["hybrid"]["metrics"]["recall@6"] == 1.0
    report = {
        "date": "2026-01-01",
        "n_questions": len(questions),
        "kinds": {"number": 2, "table": 1, "unnamed": 1},
        "index": {"n_chunks": len(sample_index), "n_filings": 2, "embedder": "lsa"},
        "systems": systems,
    }
    md = ev.render_markdown(report)
    assert "| hybrid | 1.000 |" in md or "| hybrid | 0." in md
    assert "skipped" in md and "## Misses at 6" in md


def test_evaluate_rejects_gold_missing_from_index(sample_index: HybridIndex) -> None:
    with pytest.raises(ValueError, match="t1"):
        ev.evaluate(sample_index, [_q(("no such phrase anywhere",))], rerank=False)


def test_update_readme_replaces_only_the_marked_block(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# Title\n\nIntro.\n")
    ev.update_readme("| table v1 |", "retrieval_a.md", readme)
    ev.update_readme("| table v2 |", "retrieval_b.md", readme)
    text = readme.read_text()
    assert text.startswith("# Title\n\nIntro.\n")
    assert text.count(ev.README_START) == 1
    assert "| table v2 |" in text and "retrieval_b.md" in text
    assert "v1" not in text
