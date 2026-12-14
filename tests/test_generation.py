from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest

from finrag.config import Settings
from finrag.generation import (
    NO_ANSWER,
    SYSTEM_PROMPT,
    build_prompt,
    clean_answer,
    generate,
    parse_prompt,
)
from finrag.ingest.chunker import render_row
from finrag.ingest.loader import load_corpus
from finrag.llm.providers import ExtractiveLLM
from finrag.retrieval.index import HybridIndex
from finrag.schemas import Chunk, RetrievedChunk
from finrag.text import extract_citations, split_sentences

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"


@pytest.fixture(scope="module")
def index() -> HybridIndex:
    return HybridIndex.build(load_corpus(SAMPLE).chunks, Settings())


def _rc(
    text: str, *, table: bool = False, caption: str | None = None, n: int = 0
) -> RetrievedChunk:
    chunk = Chunk(
        id=f"NWRB_FY2024_10-K::item7::{n:04d}",
        doc_id="NWRB_FY2024_10-K",
        company="Northwind Robotics Inc.",
        ticker="NWRB",
        fiscal_year=2024,
        section="7",
        section_title="MD&A",
        is_table=table,
        caption=caption,
        text=text,
    )
    return RetrievedChunk(chunk=chunk, score=1.0)


class RecordingLLM:
    name = "test:recording"

    def __init__(self, reply: str = "Revenue was $4,812 million in fiscal 2024 [1].") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, prompt: str) -> str:
        self.calls.append((system, prompt))
        return self.reply


# --- prompt layout ---------------------------------------------------------------------------


def test_prompt_round_trip() -> None:
    sources = [
        _rc("Total net revenue increased 8.0% to $4.8 billion in fiscal 2024."),
        _rc("Fiscal Year | 2024 | 2023\nServices | 1,707 | 1,505", table=True,
            caption="(in millions)", n=1),
    ]  # fmt: skip
    prompt = build_prompt("  How did revenue change?  ", sources)
    assert "[1] NWRB | FY2024 | Item 7 MD&A\nCompany: Northwind Robotics Inc.\n" in prompt
    assert "[2] NWRB | FY2024 | Item 7 MD&A | table\n" in prompt
    question, parsed = parse_prompt(prompt)
    assert question == "How did revenue change?"
    assert [s.n for s in parsed] == [1, 2]
    assert parsed[0].text == sources[0].chunk.text
    assert parsed[0].company == "Northwind Robotics Inc." and parsed[0].caption is None
    assert parsed[1].is_table and parsed[1].caption == "(in millions)"
    assert parsed[1].text == sources[1].chunk.text


def test_parse_prompt_rejects_other_text() -> None:
    with pytest.raises(ValueError):
        parse_prompt("Tell me a joke")


def test_system_prompt_carries_the_plan_rules() -> None:
    for rule in (
        "only the numbered sources",
        "[n]",
        "exactly as written",
        "fiscal year",
        NO_ANSWER,
    ):
        assert rule in SYSTEM_PROMPT


# --- generate / clean_answer -----------------------------------------------------------------


def test_generate_without_sources_makes_no_call() -> None:
    llm = RecordingLLM()
    assert generate("Anything?", [], llm) == NO_ANSWER
    assert llm.calls == []


def test_generate_sends_system_prompt_and_sources() -> None:
    llm = RecordingLLM()
    answer = generate("What was revenue?", [_rc("Revenue was $4,812 million.")], llm)
    assert answer == "Revenue was $4,812 million in fiscal 2024 [1]."
    system, prompt = llm.calls[0]
    assert system == SYSTEM_PROMPT
    assert prompt.startswith("Question: What was revenue?") and "[1] NWRB | FY2024" in prompt


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Answer:  Revenue rose [1].", "Revenue rose [1]."),
        ("The filings provided do not contain this", NO_ANSWER),
        ("I'm sorry. The filings provided do not contain this.", NO_ANSWER),
    ],
)
def test_clean_answer(raw: str, clean: str) -> None:
    assert clean_answer(raw, 3) == clean


def test_clean_answer_warns_on_citations_to_missing_sources(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        clean_answer("Revenue rose [7].", 6)
    assert "[7]" in caplog.text


# --- offline extractive answerer -------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What was Northwind's diluted EPS in FY24?", "3.44"),
        ("How did Bluefin's operating margin change?", "Operating margin was 6.1%, down 210 bps"),
        ("What was Bluefin's fuel expense in 2024?", "455"),
        ("How much did Northwind spend on R&D in fiscal 2024?", "512"),
        ("How much did Northwind's services revenue grow in fiscal 2024?", "13.4%"),
    ],
)
def test_extractive_answers_from_the_sources(
    index: HybridIndex, question: str, expected: str
) -> None:
    sources = index.search(question)
    answer = generate(question, sources, ExtractiveLLM())
    assert expected in answer
    for sentence in split_sentences(answer):
        _, cited = extract_citations(sentence)
        assert cited and all(1 <= n <= len(sources) for n in cited), sentence


@pytest.mark.parametrize(
    "question",
    ["Who is Northwind's CEO?", "What was Bluefin's dividend policy on crypto assets?"],
)
def test_extractive_says_so_when_sources_lack_the_answer(index: HybridIndex, question: str) -> None:
    assert generate(question, index.search(question), ExtractiveLLM()) == NO_ANSWER


def test_extractive_copies_prose_verbatim(index: HybridIndex) -> None:
    question = "How did Bluefin's operating margin change?"
    sources = index.search(question)
    answer = generate(question, sources, ExtractiveLLM())
    corpus = " ".join(r.chunk.text for r in sources)
    for sentence in split_sentences(answer):
        text, _ = extract_citations(sentence)
        assert re.sub(r"\s+", " ", text.rstrip(".")) in re.sub(r"\s+", " ", corpus)


def test_extractive_is_deterministic(index: HybridIndex) -> None:
    q = "What was Northwind's net income in fiscal 2024?"
    sources = index.search(q)
    assert len({generate(q, sources, ExtractiveLLM()) for _ in range(3)}) == 1


def test_extractive_takes_one_row_per_table() -> None:
    table = _rc(
        "Year | 2024 | 2023\nNet income | 688 | 590\nNet income per share | 3.44 | 2.95",
        table=True,
    )
    answer = ExtractiveLLM().complete(SYSTEM_PROMPT, build_prompt("What was net income?", [table]))
    assert answer == "Net income: 688 (2024); 590 (2023) [1]."


@pytest.mark.parametrize(
    ("row", "columns", "rendered"),
    [
        ("Services | 1,707 | 1,505", ["2024", "2023"], "Services: 1,707 (2024); 1,505 (2023)"),
        ("Services | 1,707 | 1,505", ["Segment", "2024", "2023"],
         "Services: 1,707 (2024); 1,505 (2023)"),
        ("Services | 1,707 | 1,505 | 13.4%", ["2024", "2023"], "Services: 1,707; 1,505; 13.4%"),
        ("Services | 1,707 |  | 9%", None, "Services: 1,707; 9%"),
    ],
)  # fmt: skip
def test_render_row(row: str, columns: list[str] | None, rendered: str) -> None:
    assert render_row(row, columns) == rendered
