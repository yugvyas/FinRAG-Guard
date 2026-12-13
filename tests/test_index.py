from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from finrag.cli import main
from finrag.config import Settings
from finrag.ingest.loader import load_corpus
from finrag.retrieval.index import HybridIndex
from finrag.schemas import Chunk


@pytest.fixture(scope="module")
def sample_chunks() -> list[Chunk]:
    return load_corpus(Path(__file__).resolve().parent.parent / "data" / "sample").chunks


@pytest.fixture(scope="module")
def index(sample_chunks: list[Chunk]) -> HybridIndex:
    return HybridIndex.build(sample_chunks, Settings())


def _chunk(i: int, ticker: str, year: int, text: str) -> Chunk:
    return Chunk(
        id=f"{ticker}_FY{year}_10-K::item7::{i:04d}",
        doc_id=f"{ticker}_FY{year}_10-K",
        company=f"{ticker} Holdings Inc.",
        ticker=ticker,
        fiscal_year=year,
        section="7",
        section_title="MD&A",
        text=text,
    )


# --- search behaviour on the sample corpus ----------------------------------------------------


def test_finds_the_services_revenue_figure(index: HybridIndex) -> None:
    results = index.search("How much Services revenue did Northwind report in fiscal 2024?", k=4)
    assert "Services revenue grew 13.4% to $1,707 million" in results[0].chunk.text
    assert any("Services | 1,707 | 1,505 | 13.4%" in r.chunk.text for r in results)


def test_company_name_filters_to_that_company(index: HybridIndex) -> None:
    results = index.search("What was Bluefin's fuel expense?", k=6)
    assert results and {r.chunk.ticker for r in results} == {"BLFN"}
    assert any("455" in r.chunk.text for r in results[:3])


def test_explicit_tickers_override_routing(index: HybridIndex) -> None:
    results = index.search("What was Bluefin's fuel expense?", k=6, tickers=["NWRB"])
    assert {r.chunk.ticker for r in results} == {"NWRB"}


def test_unknown_ticker_falls_back_to_full_corpus(index: HybridIndex) -> None:
    results = index.search("net income", k=10, tickers=["NOPE"])
    assert {r.chunk.ticker for r in results} == {"BLFN", "NWRB"}


def test_modes_report_their_own_ranks(index: HybridIndex) -> None:
    query = "diluted earnings per share"
    bm25 = index.search(query, k=5, mode="bm25")
    dense = index.search(query, k=5, mode="dense")
    hybrid = index.search(query, k=5)
    assert all(r.dense_rank is None and r.bm25_rank for r in bm25)
    assert all(r.bm25_rank is None and r.dense_rank for r in dense)
    assert any(r.bm25_rank and r.dense_rank for r in hybrid)
    # RRF: an unboosted top BM25 hit scores exactly 1 / (60 + 1).
    assert bm25[0].score == pytest.approx(1 / 61)


def test_results_are_sorted_and_k_is_respected(index: HybridIndex) -> None:
    results = index.search("revenue", k=4)
    assert len(results) == 4
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


# --- fiscal-year boost ------------------------------------------------------------------------


def test_year_boost_prefers_that_years_filing() -> None:
    text = "Total revenue increased because of higher volumes."
    chunks = [
        _chunk(0, "ACME", 2023, text),
        _chunk(1, "ACME", 2024, text),
        _chunk(2, "ACME", 2025, "Unrelated discussion of leases and property."),
    ]
    idx = HybridIndex.build(chunks, Settings())
    assert idx.search("ACME total revenue in fiscal 2024", k=1)[0].chunk.fiscal_year == 2024
    assert idx.search("ACME total revenue in FY23", k=1)[0].chunk.fiscal_year == 2023


def test_year_mention_boost_is_soft() -> None:
    chunks = [
        _chunk(0, "ACME", 2025, "Revenue in 2024 was 10 and revenue in 2025 was 12."),
        _chunk(1, "ACME", 2025, "Revenue in 2025 was 12."),
    ]
    idx = HybridIndex.build(chunks, Settings())
    results = idx.search("revenue 2024", k=2, mode="bm25")
    assert results[0].chunk.id.endswith("0000")
    assert len(results) == 2  # the chunk without "2024" is still returned


# --- re-ranking -------------------------------------------------------------------------------


class ReverseReranker:
    def __init__(self) -> None:
        self.seen: list[int] = []

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.seen.append(len(passages))
        return [float(i) for i in range(len(passages))]  # last candidate scores highest


def test_rerank_reorders_the_top_candidates(sample_chunks: list[Chunk]) -> None:
    s = Settings(rerank_candidates=8)
    plain = HybridIndex.build(sample_chunks, s)
    reranker = ReverseReranker()
    reranked = HybridIndex(plain.chunks, plain.bm25, plain.embedder, plain.vectors, s, reranker)
    before = plain.search("operating income", k=8)
    after = reranked.search("operating income", k=3, rerank=True)
    assert reranker.seen == [8]
    assert [r.chunk.id for r in after] == [r.chunk.id for r in before[::-1][:3]]
    assert after[0].rerank_score == 7.0


# --- persistence and CLI ----------------------------------------------------------------------


def test_save_and_load_round_trip(index: HybridIndex, tmp_path: Path) -> None:
    index.save(tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["n_chunks"] == len(index)
    assert meta["embedder"] == "lsa"
    assert meta["doc_ids"] == ["BLFN_FY2024_10-K", "NWRB_FY2024_10-K"]
    loaded = HybridIndex.load(tmp_path, Settings())
    for query in ("Northwind gross margin", "Bluefin operating margin fell"):
        a = [(r.chunk.id, r.score) for r in index.search(query)]
        b = [(r.chunk.id, r.score) for r in loaded.search(query)]
        assert [x[0] for x in a] == [x[0] for x in b]
        assert np.allclose([x[1] for x in a], [x[1] for x in b])


def test_load_rejects_missing_or_stale_indexes(index: HybridIndex, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        HybridIndex.load(tmp_path / "nothing-here", Settings())
    index.save(tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    meta["version"] = 0
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="rebuild"):
        HybridIndex.load(tmp_path, Settings())


def test_build_rejects_empty_corpus() -> None:
    with pytest.raises(ValueError):
        HybridIndex.build([], Settings())


def test_cli_ingest_index_search(
    sample_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    chunks = tmp_path / "chunks.jsonl"
    out = tmp_path / "index"
    assert main(["ingest", str(sample_dir), "--out", str(chunks)]) == 0
    assert main(["index", "--chunks", str(chunks), "--out", str(out)]) == 0
    capsys.readouterr()
    assert (
        main(["search", "Northwind diluted EPS fiscal 2024", "-k", "2", "--index", str(out)]) == 0
    )
    printed = capsys.readouterr().out
    assert "route: tickers=['NWRB'] fiscal_years=[2024]" in printed
    assert "[1] NWRB_FY2024_10-K::" in printed


def test_cli_index_needs_chunks(tmp_path: Path) -> None:
    assert main(["index", "--chunks", str(tmp_path / "missing.jsonl")]) == 1


def test_abbreviations_in_queries_are_expanded(index: HybridIndex) -> None:
    results = index.search("Northwind EPS", k=3, mode="bm25")
    assert any("per diluted share" in r.chunk.text or "per share" in r.chunk.text for r in results)


def test_cli_ask(sample_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    chunks, out = tmp_path / "chunks.jsonl", tmp_path / "index"
    assert main(["ingest", str(sample_dir), "--out", str(chunks)]) == 0
    assert main(["index", "--chunks", str(chunks), "--out", str(out)]) == 0
    capsys.readouterr()
    question = "What was Northwind's diluted EPS in FY24?"
    assert main(["ask", question, "--index", str(out), "--provider", "offline"]) == 0
    printed = capsys.readouterr().out
    assert "3.44" in printed and "[1]" in printed and "offline:extractive" in printed
    assert "Sources:" in printed and "NWRB FY2024" in printed
    assert main(["ask", question, "--index", str(out), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["question"] == question and "3.44" in data["answer"]
    assert len(data["sources"]) == 6


def test_cli_ask_reports_provider_errors(
    sample_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("FINRAG_ANTHROPIC_API_KEY", raising=False)
    chunks, out = tmp_path / "chunks.jsonl", tmp_path / "index"
    main(["ingest", str(sample_dir), "--out", str(chunks)])
    main(["index", "--chunks", str(chunks), "--out", str(out)])
    assert main(["ask", "anything?", "--index", str(out), "--provider", "anthropic"]) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
