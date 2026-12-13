"""Cited answer generation: numbered sources in, an answer with ``[n]`` after every sentence out.

The prompt is plain text in a fixed layout (:func:`build_prompt`). The offline extractive
answerer reads the same layout back with :func:`parse_prompt`, so every provider, offline
included, goes through the one ``LLM.complete(system, prompt)`` interface.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from finrag.schemas import RetrievedChunk
from finrag.text import extract_citations, split_sentences

if TYPE_CHECKING:
    from finrag.llm.providers import LLM

logger = logging.getLogger(__name__)

NO_ANSWER = "The filings provided do not contain this."

SYSTEM_PROMPT = f"""You answer questions about companies' SEC 10-K filings using only the \
numbered sources you are given.

Rules:
- Use only the numbered sources. Do not use outside knowledge.
- Put the citation [n] of the source you used after every sentence, before its final period, \
e.g. "Revenue was $4,812 million in fiscal 2024 [2]." Cite several sources as [1][3].
- Copy numbers exactly as written in the source, with their units and period. Never compute a \
figure that is not stated, unless you show the inputs and cite the source of each.
- Name the fiscal year for every figure. Each source header reads "TICKER | FY<year> | Item"; \
a filing also reports prior-year comparatives, so check which column or year a figure belongs to.
- If the sources do not contain the answer, reply exactly: "{NO_ANSWER}"
- Answer in at most 4 sentences of plain prose. No headings, no bullet points, no preamble."""

_INSTRUCTION = "Answer the question using only the sources above. Cite [n] after every sentence."
# "[3] AAPL | FY2025 | Item 7 MD&A | table": the header line of one source block.
_SOURCE_HEADER = re.compile(
    r"^\[(\d+)\] ([A-Z][A-Z0-9.\-]{0,9}) \| FY(\d{4}) \| (.+)$", re.MULTILINE
)


@dataclass(frozen=True)
class PromptSource:
    """One numbered source as written into (and read back from) the prompt."""

    n: int
    ticker: str
    fiscal_year: int
    label: str  # "Item 7 MD&A", with " | table" for tables
    company: str | None
    caption: str | None
    text: str

    @property
    def is_table(self) -> bool:
        return self.label.endswith("| table")


def source_header(n: int, r: RetrievedChunk) -> str:
    c = r.chunk
    item = f"Item {c.section}" if c.section != "full" else "Full document"
    label = f"{item} {c.section_title}".strip()
    return f"[{n}] {c.ticker} | FY{c.fiscal_year} | {label}{' | table' if c.is_table else ''}"


def build_prompt(question: str, sources: list[RetrievedChunk]) -> str:
    blocks = []
    for n, r in enumerate(sources, 1):
        lines = [source_header(n, r), f"Company: {r.chunk.company}"]
        if r.chunk.caption:
            lines.append(f"Caption: {r.chunk.caption}")
        lines.append(r.chunk.text.strip())
        blocks.append("\n".join(lines))
    body = "\n\n".join(blocks)
    return f"Question: {question.strip()}\n\nSources:\n\n{body}\n\n{_INSTRUCTION}"


def parse_prompt(prompt: str) -> tuple[str, list[PromptSource]]:
    """Inverse of :func:`build_prompt`: the question and the numbered sources."""
    m = re.match(r"Question: (.*?)\n\nSources:\n\n", prompt, re.S)
    if not m:
        raise ValueError("Prompt is not in the FinRAG source layout")
    question = m.group(1).strip()
    body = prompt[m.end() :]
    if body.endswith(_INSTRUCTION):
        body = body[: -len(_INSTRUCTION)]
    headers = list(_SOURCE_HEADER.finditer(body))
    sources = []
    for i, h in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(body)
        text = body[h.end() : end].strip("\n")
        company = caption = None
        if text.startswith("Company: "):
            company, _, text = text.partition("\n")
            company = company.removeprefix("Company: ")
        if text.startswith("Caption: "):
            caption, _, text = text.partition("\n")
            caption = caption.removeprefix("Caption: ")
        sources.append(
            PromptSource(
                n=int(h.group(1)),
                ticker=h.group(2),
                fiscal_year=int(h.group(3)),
                label=h.group(4),
                company=company,
                caption=caption,
                text=text.strip(),
            )
        )
    return question, sources


def clean_answer(answer: str, n_sources: int) -> str:
    """Tidy model output and warn about citations that point at no source."""
    text = re.sub(r"[ \t]+", " ", answer.strip())
    text = re.sub(r"^(?:answer|response)\s*:\s*", "", text, flags=re.I)
    if NO_ANSWER.rstrip(".").lower() in text.lower() and len(text) < len(NO_ANSWER) + 40:
        return NO_ANSWER
    for sentence in split_sentences(text):
        _, cited = extract_citations(sentence)
        bad = [n for n in cited if not 1 <= n <= n_sources]
        if bad:
            logger.warning("Answer cites missing source(s) %s: %r", bad, sentence[:120])
    return text


def generate(question: str, sources: list[RetrievedChunk], llm: LLM) -> str:
    """Answer ``question`` from ``sources`` with ``llm``; no sources means no call."""
    if not sources:
        return NO_ANSWER
    raw = llm.complete(SYSTEM_PROMPT, build_prompt(question, sources))
    return clean_answer(raw, len(sources))
