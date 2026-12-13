from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest

from finrag.config import Settings
from finrag.ingest.chunker import chunk_filing, header_rows, pack_sentences, split_table
from finrag.ingest.edgar import parse_filing_html
from finrag.ingest.loader import read_meta
from finrag.schemas import Chunk, FilingMeta, Section, TextBlock

META = FilingMeta(company="Fixture Corp.", ticker="FIXT", fiscal_year=2024)


def _sample_chunks(sample_dir: Path, ticker: str, **settings: object) -> list[Chunk]:
    path = sample_dir / f"{ticker}_FY2024_10-K.htm"
    s = Settings(**settings)  # type: ignore[arg-type]
    sections = parse_filing_html(path.read_bytes(), min_section_chars=s.min_section_chars)
    return chunk_filing(read_meta(path), sections, s)


# --- prose packing ----------------------------------------------------------------------------


def test_pack_sentences_respects_budget_and_overlaps() -> None:
    sentences = [f"Sentence number {i} has some words in it." for i in range(30)]
    windows = pack_sentences(sentences, max_chars=200, overlap_chars=60)
    assert len(windows) > 1
    assert all(len(w) <= 200 for w in windows)
    for prev, nxt in pairwise(windows):
        last_sentence = prev.split(". ")[-1]
        assert nxt.startswith(last_sentence.rstrip(".")), "trailing sentence carried over"
    # Every sentence appears somewhere.
    joined = " ".join(windows)
    assert all(s in joined for s in sentences)


def test_pack_sentences_no_overlap_when_sentences_too_long() -> None:
    sentences = ["A" * 120 + ".", "B" * 120 + ".", "C" * 120 + "."]
    assert pack_sentences(sentences, max_chars=200, overlap_chars=50) == sentences


def test_pack_sentences_splits_a_huge_sentence_at_words() -> None:
    sentence = " ".join(["word"] * 200)
    windows = pack_sentences([sentence], max_chars=100, overlap_chars=0)
    assert all(len(w) <= 100 for w in windows)
    assert " ".join(windows) == sentence


def test_pack_sentences_empty() -> None:
    assert pack_sentences([], 100, 10) == []


# --- table header detection and splitting ------------------------------------------------------


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (["Years ended September 30, | 2024 | 2023", "Net revenue | 4,812 | 4,455"], 1),
        (["Fiscal Year", "2024 | 2023 | Change", "Services | 1,707 | 1,505 | 13.4%"], 2),
        (["Dec. 31, 2024 | Dec. 31, 2023", "Cash | 310 | 280"], 1),
        (["Revenue | 1 | 2"], 0),
        (["Just | words", "More | words"], 0),
    ],
)
def test_header_rows(rows: list[str], expected: int) -> None:
    assert header_rows(rows) == rows[:expected]


def test_split_table_repeats_header_and_never_cuts_rows() -> None:
    header = "Years ended December 31, | 2024 | 2023"
    body = [f"Line item {i} | {1000 + i:,} | {900 + i:,}" for i in range(40)]
    pieces = split_table([header, *body], max_chars=300)
    assert len(pieces) > 1
    for piece in pieces:
        assert piece[0] == header
        assert len("\n".join(piece)) <= 300
    assert [row for piece in pieces for row in piece[1:]] == body


def test_split_table_keeps_an_oversized_row_whole() -> None:
    rows = ["Item | 2024", "Very long label " * 30 + "| 1,234"]
    assert split_table(rows, max_chars=50) == [rows]


# --- whole filings ----------------------------------------------------------------------------


def test_chunk_metadata_and_ids(sample_dir: Path) -> None:
    chunks = _sample_chunks(sample_dir, "NWRB")
    assert len({c.id for c in chunks}) == len(chunks)
    assert chunks[0].id == "NWRB_FY2024_10-K::item1::0000"
    for chunk in chunks:
        assert chunk.doc_id == "NWRB_FY2024_10-K"
        assert (chunk.company, chunk.ticker, chunk.fiscal_year) == (
            "Northwind Robotics Inc.",
            "NWRB",
            2024,
        )
        assert chunk.section in {"1", "1A", "7", "7A", "8", "9A"}


def test_table_chunks_carry_their_units_caption(sample_dir: Path) -> None:
    tables = {c.section: c for c in _sample_chunks(sample_dir, "NWRB") if c.is_table}
    assert tables["7"].caption == (
        "The following table presents net revenue by segment (in millions, except percentages):"
    )
    assert tables["8"].caption == "(In millions, except per-share amounts)"
    assert "Services | 1,707 | 1,505 | 13.4%" in tables["7"].text.splitlines()
    assert (
        tables["8"]
        .index_text()
        .startswith(
            "Northwind Robotics Inc. NWRB fiscal year 2024 Item 8 Financial Statements\n"
            "(In millions, except per-share amounts)\n"
        )
    )


def test_no_table_row_is_split(sample_dir: Path) -> None:
    path = sample_dir / "NWRB_FY2024_10-K.htm"
    original_rows = {
        row
        for section in parse_filing_html(path.read_bytes())
        for block in section.blocks
        if block.kind == "table"
        for row in block.rows
    }
    # A tiny budget forces the statement to split; rows must still come through whole.
    chunks = _sample_chunks(sample_dir, "NWRB", table_chunk_chars=150)
    statement = [c for c in chunks if c.is_table and c.section == "8"]
    assert len(statement) > 1
    for chunk in statement:
        assert chunk.text.splitlines()[0] == "Years ended September 30, | 2024 | 2023"
    for chunk in (c for c in chunks if c.is_table):
        assert set(chunk.text.splitlines()) <= original_rows


def test_prose_chunks_keep_numbers_intact(sample_dir: Path) -> None:
    prose = [c for c in _sample_chunks(sample_dir, "NWRB") if not c.is_table]
    assert any("increased 8.0% to $4.8 billion in fiscal 2024" in c.text for c in prose)
    assert all(len(c.text) <= 900 for c in prose)


def test_prose_does_not_cross_tables() -> None:
    section = Section(
        item="7",
        title="MD&A",
        blocks=[
            TextBlock(kind="text", text="Before the table."),
            TextBlock(kind="table", text="Item | 2024\nRevenue | 10"),
            TextBlock(kind="text", text="After the table."),
        ],
    )
    chunks = chunk_filing(META, [section], Settings())
    assert [(c.is_table, c.text) for c in chunks] == [
        (False, "Before the table."),
        (True, "Item | 2024\nRevenue | 10"),
        (False, "After the table."),
    ]
    assert chunks[1].caption == "Before the table."
