"""Load a folder of filings (HTML, PDF or text, each with a ``.meta.json`` sidecar) into chunks."""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from finrag.config import Settings, get_settings
from finrag.ingest.chunker import chunk_filing
from finrag.ingest.edgar import parse_filing_html, parse_filing_text
from finrag.schemas import Chunk, FilingMeta, Section

logger = logging.getLogger(__name__)

FILING_SUFFIXES = (".htm", ".html", ".pdf", ".txt")
# "AAPL_FY2024_10-K" → ticker, fiscal year, form. Used when a filing has no sidecar.
_FILENAME = re.compile(r"^(?P<ticker>[A-Za-z][A-Za-z.\-]*)_FY(?P<year>\d{4})_(?P<form>10-K)$")
# Items the plan requires every filing to have (gate for Phase 1).
REQUIRED_ITEMS = ("7", "8")


@dataclass
class DocStats:
    doc_id: str
    sections: list[str]
    chunks: int
    table_chunks: int
    chunks_per_item: dict[str, int]

    @property
    def missing_required(self) -> list[str]:
        return [item for item in REQUIRED_ITEMS if item not in self.sections]


@dataclass
class Corpus:
    chunks: list[Chunk] = field(default_factory=list)
    stats: list[DocStats] = field(default_factory=list)


def meta_path_for(path: Path) -> Path:
    """``AAPL_FY2024_10-K.htm`` → ``AAPL_FY2024_10-K.meta.json``."""
    return path.with_name(f"{path.stem}.meta.json")


def read_meta(path: Path) -> FilingMeta:
    """Read the sidecar, or derive minimal metadata from a ``TICKER_FY2024_10-K`` file name."""
    sidecar = meta_path_for(path)
    if sidecar.exists():
        return FilingMeta.model_validate_json(sidecar.read_text(encoding="utf-8"))
    m = _FILENAME.match(path.stem)
    if not m:
        raise ValueError(
            f"{path.name}: no {sidecar.name} sidecar and the name isn't TICKER_FY2024_10-K"
        )
    ticker = m.group("ticker").upper()
    logger.warning("%s: no sidecar; using the ticker as the company name", path.name)
    return FilingMeta(
        company=ticker, ticker=ticker, fiscal_year=int(m.group("year")), form=m.group("form")
    )


def read_sections(path: Path, *, min_section_chars: int) -> list[Section]:
    suffix = path.suffix.lower()
    if suffix in (".htm", ".html"):
        # Bytes, so BeautifulSoup can detect the encoding (EDGAR has some windows-1252 files).
        return parse_filing_html(path.read_bytes(), min_section_chars=min_section_chars)
    if suffix == ".pdf":
        from pypdf import PdfReader

        text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        return parse_filing_text(text, min_section_chars=min_section_chars)
    if suffix == ".txt":
        return parse_filing_text(path.read_text(encoding="utf-8", errors="replace"),
                                 min_section_chars=min_section_chars)  # fmt: skip
    raise ValueError(f"Unsupported filing type: {path.name}")


def iter_filing_paths(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in FILING_SUFFIXES
    )


def load_filing(path: Path, settings: Settings | None = None) -> tuple[DocStats, list[Chunk]]:
    s = settings or get_settings()
    meta = read_meta(path)
    sections = read_sections(path, min_section_chars=s.min_section_chars)
    chunks = chunk_filing(meta, sections, s)
    stats = DocStats(
        doc_id=meta.doc_id,
        sections=[sec.item for sec in sections],
        chunks=len(chunks),
        table_chunks=sum(c.is_table for c in chunks),
        chunks_per_item=dict(Counter(c.section for c in chunks)),
    )
    return stats, chunks


def load_corpus(folder: Path, settings: Settings | None = None) -> Corpus:
    """Parse and chunk every filing in ``folder``, logging per-filing and per-Item counts."""
    s = settings or get_settings()
    corpus = Corpus()
    seen: set[str] = set()
    paths = iter_filing_paths(folder)
    if not paths:
        raise FileNotFoundError(f"No filings ({', '.join(FILING_SUFFIXES)}) in {folder}")
    for path in paths:
        stats, chunks = load_filing(path, s)
        if stats.doc_id in seen:
            logger.warning("%s: duplicate of %s, skipped", path.name, stats.doc_id)
            continue
        seen.add(stats.doc_id)
        corpus.chunks.extend(chunks)
        corpus.stats.append(stats)
        logger.info(
            "%s: %d sections, %d chunks (%d tables)",
            stats.doc_id, len(stats.sections), stats.chunks, stats.table_chunks,
        )  # fmt: skip
        if stats.missing_required:
            logger.warning(
                "%s: missing Item(s) %s", stats.doc_id, ", ".join(stats.missing_required)
            )
    return corpus


def format_stats(stats: list[DocStats]) -> str:
    """Plain-text table: one row per filing, chunk counts per Item, and a total row."""
    items = sorted({i for st in stats for i in st.chunks_per_item}, key=_item_sort_key)
    header = ["doc_id", "chunks", "tables", *items, "missing"]
    rows = [
        [
            st.doc_id,
            str(st.chunks),
            str(st.table_chunks),
            *(str(st.chunks_per_item.get(i, "")) for i in items),
            ",".join(st.missing_required) or "-",
        ]
        for st in stats
    ]
    rows.append(
        [
            f"TOTAL ({len(stats)} filings)",
            str(sum(st.chunks for st in stats)),
            str(sum(st.table_chunks for st in stats)),
            *(str(sum(st.chunks_per_item.get(i, 0) for st in stats)) for i in items),
            "",
        ]
    )
    widths = [max(len(r[c]) for r in [header, *rows]) for c in range(len(header))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(r, widths, strict=True)) for r in rows]
    head = "  ".join(cell.ljust(w) for cell, w in zip(header, widths, strict=True))
    return "\n".join([head, "-" * len(head), *lines]).rstrip()


def _item_sort_key(item: str) -> tuple[int, str]:
    m = re.match(r"(\d+)(.*)", item)
    return (int(m.group(1)), m.group(2)) if m else (999, item)


def write_chunks_jsonl(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")


def read_chunks_jsonl(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]
