"""Split Item sections into retrieval chunks.

- Prose: sentence-packed windows of about ``chunk_chars`` with ``chunk_overlap_chars`` of
  trailing-sentence overlap. Sentences come from the finance-safe splitter.
- Tables: never split mid-row. Long tables are split between rows with the header rows repeated.
  A short paragraph right above a table becomes its caption, because it usually carries the units
  ("in millions, except per-share data").
"""

from __future__ import annotations

import re

from finrag.config import Settings, get_settings
from finrag.schemas import Chunk, FilingMeta, Section, TextBlock
from finrag.text import split_sentences

# A cell that is only a year or a period label: "2024", "FY2024", "Fiscal 2023",
# "September 28, 2024", "Dec. 31, 2023". Header rows are made of these and words.
_PERIOD_CELL = re.compile(
    r"""^(?:
        (?:fiscal\s+|fy\s?)?(?:19|20)\d{2}                      # 2024, Fiscal 2024, FY2024
      | [a-z]{3,9}\.?\s+\d{1,2},?\s+(?:19|20)\d{2}              # September 28, 2024
    )$""",
    re.IGNORECASE | re.VERBOSE,
)
_DIGIT = re.compile(r"\d")
_MAX_HEADER_ROWS = 3


# --------------------------------------------------------------------------------------------
# Prose
# --------------------------------------------------------------------------------------------


def _split_long(sentence: str, max_chars: int) -> list[str]:
    """Break a sentence longer than ``max_chars`` at word boundaries."""
    if len(sentence) <= max_chars:
        return [sentence]
    pieces: list[str] = []
    current = ""
    for word in sentence.split(" "):
        candidate = f"{current} {word}" if current else word
        if current and len(candidate) > max_chars:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def pack_sentences(sentences: list[str], max_chars: int, overlap_chars: int) -> list[str]:
    """Greedily pack sentences into windows, carrying trailing sentences over as overlap."""
    windows: list[str] = []
    current: list[str] = []

    def length(parts: list[str]) -> int:
        return sum(len(p) for p in parts) + max(len(parts) - 1, 0)

    for sentence in (p for s in sentences for p in _split_long(s, max_chars)):
        if current and length([*current, sentence]) > max_chars:
            windows.append(" ".join(current))
            tail: list[str] = []
            for prev in reversed(current):
                if length([prev, *tail]) > overlap_chars:
                    break
                tail.insert(0, prev)
            # Never carry the whole previous window over; that would just duplicate it.
            current = tail if len(tail) < len(current) else []
        current.append(sentence)
    if current:
        windows.append(" ".join(current))
    return windows


# --------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------


def _is_data_row(row: str) -> bool:
    """A row with a label and at least one value that isn't a year or a date."""
    cells = row.split(" | ")
    return len(cells) >= 2 and any(
        _DIGIT.search(cell) and not _PERIOD_CELL.match(cell.strip()) for cell in cells[1:]
    )


def header_rows(rows: list[str]) -> list[str]:
    """Leading rows before the first data row (column labels, years, units), at most 3."""
    for i, row in enumerate(rows):
        if _is_data_row(row):
            return rows[: min(i, _MAX_HEADER_ROWS)]
    return []


def column_labels(header: list[str]) -> list[str] | None:
    """The last multi-cell header row as column labels: ['2024', '2023', 'Change']."""
    multi = [h for h in header if " | " in h]
    return [c.strip() for c in multi[-1].split(" | ")] if multi else None


def render_row(row: str, columns: list[str] | None) -> str:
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


def table_sentences(text: str) -> list[str]:
    """A table chunk's data rows, each rendered with its column labels (see render_row)."""
    rows = [r for r in text.split("\n") if r.strip()]
    head = header_rows(rows)
    columns = column_labels(head)
    return [render_row(r, columns) for r in rows[len(head) :] if " | " in r]


def split_table(rows: list[str], max_chars: int) -> list[list[str]]:
    """Split table rows into pieces of at most ``max_chars`` (unless a single row is longer),
    repeating the header rows at the top of each piece. Rows are never cut."""
    header = header_rows(rows)
    body = rows[len(header) :]
    if not body:
        return [rows]
    pieces: list[list[str]] = []
    current = list(header)
    for row in body:
        has_body = len(current) > len(header)
        if has_body and len("\n".join([*current, row])) > max_chars:
            pieces.append(current)
            current = list(header)
        current.append(row)
    pieces.append(current)
    return pieces


# --------------------------------------------------------------------------------------------
# Sections → chunks
# --------------------------------------------------------------------------------------------


def _section_slug(item: str) -> str:
    return "full" if item == "full" else f"item{item.lower()}"


def _section_pieces(section: Section, s: Settings) -> list[tuple[str, bool, str | None]]:
    """One section → ``(text, is_table, caption)`` pieces in document order. Prose never runs
    across a table: the sentences gathered so far are packed when a table starts."""
    pieces: list[tuple[str, bool, str | None]] = []
    sentences: list[str] = []
    previous: TextBlock | None = None
    for block in [*section.blocks, None]:  # None flushes the trailing prose
        if block is not None and block.kind == "text":
            sentences.extend(split_sentences(block.text))
            previous = block
            continue
        for window in pack_sentences(sentences, s.chunk_chars, s.chunk_overlap_chars):
            pieces.append((window, False, None))
        sentences = []
        if block is None:
            break
        caption = None
        if (
            previous is not None
            and previous.kind == "text"
            and len(previous.text) <= s.caption_max_chars
        ):
            caption = previous.text
        for rows in split_table(block.rows, s.table_chunk_chars):
            pieces.append(("\n".join(rows), True, caption))
        previous = block
    return pieces


def chunk_filing(
    meta: FilingMeta, sections: list[Section], settings: Settings | None = None
) -> list[Chunk]:
    """Turn a parsed filing into chunks with full metadata and ids like
    ``AAPL_FY2024_10-K::item7::0012``."""
    s = settings or get_settings()
    chunks: list[Chunk] = []
    for section in sections:
        for text, is_table, caption in _section_pieces(section, s):
            chunks.append(
                Chunk(
                    id=f"{meta.doc_id}::{_section_slug(section.item)}::{len(chunks):04d}",
                    doc_id=meta.doc_id,
                    company=meta.company,
                    ticker=meta.ticker,
                    fiscal_year=meta.fiscal_year,
                    form=meta.form,
                    section=section.item,
                    section_title=section.title,
                    is_table=is_table,
                    caption=caption,
                    text=text,
                )
            )
    return chunks
