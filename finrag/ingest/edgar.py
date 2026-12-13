"""Parse EDGAR 10-K HTML (including inline XBRL) into Item sections.

Pipeline: strip non-content markup → render tables as pipe-separated rows → flatten the rest into
paragraphs in document order → find Item headings → keep one section per Item.
"""

from __future__ import annotations

import logging
import re
import warnings
from collections import Counter

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from finrag.schemas import Section, TextBlock
from finrag.text import normalize_text

logger = logging.getLogger(__name__)

# Short, consistent titles per Item. Filers word their headings differently; these keep the
# contextual chunk header ("Apple AAPL fiscal year 2024 Item 7 MD&A") uniform across filers.
ITEM_TITLES: dict[str, str] = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Common Equity",
    "6": "Reserved",
    "7": "MD&A",
    "7A": "Market Risk Disclosures",
    "8": "Financial Statements",
    "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Foreign Jurisdiction Inspections",
    "10": "Directors and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership",
    "13": "Relationships and Director Independence",
    "14": "Principal Accountant Fees",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}

# Elements that start a new line of text. Everything else (span, font, b, ix:*) is inline.
_BLOCK_TAGS = [
    "p", "div", "br", "tr", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6",
    "section", "article", "header", "footer", "center", "blockquote", "hr", "body",
]  # fmt: skip
_TABLE_PLACEHOLDER = "@@TABLE_{}@@"
_PLACEHOLDER_RE = re.compile(r"^@@TABLE_(\d+)@@$")
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none", re.IGNORECASE)

# Cells that EDGAR splits off from their number: "$" before it, ")" or "%" after it.
_PREFIX_CELLS = {"$", "(", "$(", "($"}
_SUFFIX_CELLS = {")", "%", ")%", "%)"}

# An Item heading paragraph, e.g. "Item 7. Management's Discussion...", "ITEM 1A: RISK FACTORS",
# "PART II, Item 8", or "Items 1 and 2. Business and Properties" (counted as Item 1).
#   group 1: the Item number with optional letter; group 2: the rest (the title, maybe empty).
# The letter must not be followed by another letter, so "Item 1 Business" is Item 1, not "1B".
_ITEM_HEADING = re.compile(
    r"""
    ^(?:part\s+[ivx]+\s*[,.\-:]?\s*)?                      # optional "PART II,"
    items?\s+(\d{1,2}(?:\s?[a-c](?![a-z]))?)               # "Item 7" / "Item 1A" / "Items 1"
    (?:\s*(?:and|&|,)\s*\d{1,2}(?:\s?[a-c](?![a-z]))?)*    # "... and 2" in combined headings
    \s*[.:\-]?\s*                                          # punctuation after the number
    (.*)$                                                  # title
    """,
    re.IGNORECASE | re.VERBOSE,
)
_MAX_HEADING_CHARS = 200
# A bare "PART II" line between Items. It belongs to no Item, so it is dropped.
_PART_LINE = re.compile(r"^part\s+[ivx]+\.?$", re.IGNORECASE)
_ITEM_RANK = {item: rank for rank, item in enumerate(ITEM_TITLES)}

# Attached annual reports. Some filers (banks such as JPM, and NVDA for its statements) make
# Items 7 and 8 one-line pointers ("appears on pages 46-160", "set forth in Item 15") and attach
# the real content after Item 15. Once past Item 8, a paragraph that is exactly one of these
# headings starts the real Item, but only if that Item's own section is thin (a pointer).
_ATTACHED_ANCHORS: list[tuple[str, re.Pattern[str]]] = [
    (
        "7",
        re.compile(
            r"^management.s discussion and analysis"
            r"(?: of financial condition and results of operations)?\.?$",
            re.IGNORECASE,
        ),
    ),
    (
        "8",
        re.compile(
            r"^(?:report of independent registered public accounting firms?"
            r"|consolidated (?:statements? of (?:income|operations|earnings)|balance sheets?))\.?$",
            re.IGNORECASE,
        ),
    ),
    ("15", re.compile(r"^(?:exhibit index|index to exhibits)\.?$", re.IGNORECASE)),
]
_ANCHOR_MAX_CHARS = 90
# An Item 7 or 8 smaller than this is treated as a pointer when an attached report follows.
_THIN_SECTION_CHARS = 2000

# Page furniture: page numbers, "Table of Contents" back-links, lone bullet glyphs, rules.
_FURNITURE = re.compile(
    r"""^(?:
        \d{1,3} | page\s+\d{1,3}               # page numbers
      | table\ of\ contents                    # back-links
      | [\u2022\u25cf\u25aa\u25e6\u25a0o\-\u2013]  # a bullet glyph on its own line
      | _{3,}                                  # horizontal rules
    )$""",
    re.IGNORECASE | re.VERBOSE,
)
# Running headers/footers ("JPMorgan Chase & Co./2025 Form 10-K 44") repeat on every page. Real
# short lines repeat far less often: across 20 real 10-Ks, page furniture repeated 20-144 times
# per filing while the most repeated real line ("partially offset by") appeared 10 times.
_RUNNING_LINE_MAX_CHARS = 80
_RUNNING_LINE_MIN_REPEATS = 20
_DIGITS = re.compile(r"\d+")


# --------------------------------------------------------------------------------------------
# HTML → blocks
# --------------------------------------------------------------------------------------------


# Spaces just inside parentheses or before "%" in a number: "( 321 )" → "(321)", "12.3 %" → "12.3%".
_SPACE_AFTER_PAREN = re.compile(r"\(\s+(?=[\d$.])")
_SPACE_BEFORE_CLOSE = re.compile(r"(?<=[\d.])\s+(?=[)%])")
_CELL_BREAK_TAGS = ["br", "p", "div", "li"]


def _cell_text(cell: Tag) -> str:
    """Cell text with inline pieces joined directly. iXBRL splits numbers across tags
    ("<span>1</span><span>6</span>"), so a separator would turn "16" into "1 6". Only line
    breaks and block elements inside the cell become spaces."""
    for tag in cell.find_all(_CELL_BREAK_TAGS):
        tag.insert_after(" ")
    text = normalize_text(cell.get_text()).replace("\n", " ")
    text = _SPACE_AFTER_PAREN.sub("(", text)
    return _SPACE_BEFORE_CLOSE.sub("", text)


def _merge_cells(cells: list[str]) -> list[str]:
    """Drop empty and '$' cells; glue '(' onto the next cell and ')' / '%' onto the previous.

    EDGAR tables put "$", "(1,234" and ")" in separate cells. Gluing them back keeps
    "(1,234)" readable as a negative and "12.3%" as a percentage.
    """
    out: list[str] = []
    prefix = ""
    for cell in cells:
        if not cell:
            continue
        if cell in _PREFIX_CELLS:
            prefix = "(" if "(" in cell else prefix
            continue
        if cell in _SUFFIX_CELLS:
            if out:
                out[-1] += cell
            continue
        if cell.startswith("$ "):
            cell = "$" + cell[2:]
        out.append(prefix + cell)
        prefix = ""
    return out


def _render_table(table: Tag) -> list[str]:
    rows: list[str] = []
    for tr in table.find_all("tr"):
        cells = _merge_cells([_cell_text(td) for td in tr.find_all(["td", "th"])])
        if cells:
            rows.append(" | ".join(cells))
    return rows


def html_to_blocks(html: str | bytes) -> list[TextBlock]:
    """Flatten filing HTML into paragraphs and tables, in document order."""
    # Inline XBRL files start with <?xml ...?> but are XHTML; the HTML parser is the right one.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")

    for tag in soup.find_all(["script", "style", "head", "ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=_HIDDEN_STYLE):
        tag.decompose()

    tables: list[list[str]] = []
    for table in soup.find_all("table"):
        if table.find_parent("table") is not None:
            continue  # nested tables are rendered as part of their outer table
        rows = _render_table(table)
        if len(rows) <= 1 or max(r.count(" | ") for r in rows) == 0:
            # Layout table: a single row or a single column. Treat as ordinary text, so headings
            # laid out as "Item 7. | Management's Discussion" are still found.
            text = "\n".join(r.replace(" | ", " ") for r in rows)
            table.replace_with(f"\n{text}\n")
        else:
            table.replace_with(f"\n{_TABLE_PLACEHOLDER.format(len(tables))}\n")
            tables.append(rows)

    for br in soup.find_all("br"):
        br.replace_with("\n")
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")

    blocks: list[TextBlock] = []
    for raw_line in soup.get_text().split("\n"):
        line = normalize_text(raw_line)
        if not line:
            continue
        m = _PLACEHOLDER_RE.match(line)
        if m:
            blocks.append(TextBlock(kind="table", text="\n".join(tables[int(m.group(1))])))
        else:
            blocks.append(TextBlock(kind="text", text=line))
    return blocks


def text_to_blocks(text: str) -> list[TextBlock]:
    """Plain text (e.g. extracted from a PDF) → one block per non-empty line."""
    return [
        TextBlock(kind="text", text=line)
        for line in (normalize_text(raw) for raw in text.split("\n"))
        if line
    ]


# --------------------------------------------------------------------------------------------
# Blocks → Item sections
# --------------------------------------------------------------------------------------------


def match_item_heading(text: str) -> tuple[str, str] | None:
    """Return ``(item, title)`` if a paragraph is an Item heading, else None.

    >>> match_item_heading("ITEM 1A. RISK FACTORS")
    ('1A', 'RISK FACTORS')
    >>> match_item_heading("Item 8 of this Form 10-K contains the statements.") is None
    True
    """
    if len(text) > _MAX_HEADING_CHARS:
        return None
    m = _ITEM_HEADING.match(text.strip())
    if not m:
        return None
    item = m.group(1).replace(" ", "").upper()
    title = m.group(2).strip().strip(".:- ")
    if item not in ITEM_TITLES:
        return None
    # A cross-reference ("Item 8 of this report") continues in lower case; a heading doesn't.
    if title and not (title[0].isupper() or title[0] in "\"'(["):
        return None
    return item, title


def split_items(blocks: list[TextBlock], *, min_section_chars: int = 200) -> list[Section]:
    """Group blocks into one section per Item.

    - Table-of-contents entries produce tiny sections; anything under ``min_section_chars`` is
      dropped, and the longest occurrence of each Item wins.
    - A repeated heading for the Item already open (a running page header) continues it.
    - When Items 7 or 8 are only pointers to an annual report attached after Item 15, that
      report's own MD&A and financial-statement headings start the real Items 7 and 8.
    - If no Item survives, the whole document becomes a single ``full`` section.
    """
    candidates: list[Section] = []
    current: Section | None = None
    pending_title = False  # heading had no title; take the next short paragraph as the title
    past_item_8 = False  # inside Items 9-16, where an attached report can start
    relocated: set[int] = set()  # ids of sections started by an attached-report anchor

    def is_thin(item: str) -> bool:
        sizes = [c.char_count for c in candidates if c.item == item and id(c) not in relocated]
        return max(sizes, default=0) < _THIN_SECTION_CHARS

    def anchor_item(text: str) -> str | None:
        if not past_item_8 or current is None or len(text) > _ANCHOR_MAX_CHARS:
            return None
        for item, pattern in _ATTACHED_ANCHORS:
            if pattern.match(text):
                return item
        return None

    for block in blocks:
        if block.kind == "text" and _PART_LINE.match(block.text):
            continue
        heading = match_item_heading(block.text) if block.kind == "text" else None
        if heading is not None:
            item, _ = heading
            past_item_8 = _ITEM_RANK[item] > _ITEM_RANK["8"]
            if current is not None and current.item == item:
                continue  # running header for the open Item
            current = Section(item=item, title=ITEM_TITLES[item])
            candidates.append(current)
            pending_title = not heading[1]
            continue

        anchor = anchor_item(block.text) if block.kind == "text" else None
        if anchor is not None and current is not None:
            if anchor == current.item == "7":
                continue  # "Management's discussion and analysis" repeated as a page header
            starts_report = anchor in ("7", "8") and is_thin(anchor)
            returns_to_exhibits = anchor == "15" and id(current) in relocated
            if anchor != current.item and (starts_report or returns_to_exhibits):
                current = Section(item=anchor, title=ITEM_TITLES[anchor])
                candidates.append(current)
                relocated.add(id(current))
                if anchor == "7":
                    continue  # the heading itself carries no content

        if current is None:
            continue  # cover page and anything before the first Item
        if pending_title:
            pending_title = False
            if block.kind == "text" and len(block.text) <= _MAX_HEADING_CHARS:
                continue  # the title line of a heading split over two elements
        current.blocks.append(block)

    best: dict[str, tuple[int, Section]] = {}
    for position, section in enumerate(candidates):
        if section.char_count < min_section_chars:
            continue
        kept = best.get(section.item)
        if kept is None or section.char_count > kept[1].char_count:
            best[section.item] = (position, section)

    # Item order, which is document order except for content moved from an attached report.
    sections = [s for _, s in sorted(best.values(), key=lambda pair: _ITEM_RANK[pair[1].item])]
    if sections:
        return sections

    content = [b for b in blocks if b.text]
    logger.warning("No Item headings found; falling back to a single 'full' section.")
    return [Section(item="full", title="Full document", blocks=content)] if content else []


def drop_page_furniture(blocks: list[TextBlock]) -> list[TextBlock]:
    """Remove page numbers, "Table of Contents" links, lone bullets and running headers/footers.

    A running line is a short paragraph that repeats at least ``_RUNNING_LINE_MIN_REPEATS``
    times in the filing, compared with its digits masked (footers carry page numbers). Item
    headings and attached-report headings are always kept: sectioning depends on them.
    """

    def key(text: str) -> str:
        return _DIGITS.sub("#", text.lower())

    def is_structural(text: str) -> bool:
        return match_item_heading(text) is not None or any(
            pattern.match(text) for _, pattern in _ATTACHED_ANCHORS
        )

    short = [
        key(b.text) for b in blocks if b.kind == "text" and len(b.text) <= _RUNNING_LINE_MAX_CHARS
    ]
    running = {k for k, n in Counter(short).items() if n >= _RUNNING_LINE_MIN_REPEATS}
    kept: list[TextBlock] = []
    for block in blocks:
        text = block.text
        if block.kind == "text" and not is_structural(text):
            if _FURNITURE.match(text):
                continue
            if len(text) <= _RUNNING_LINE_MAX_CHARS and key(text) in running:
                continue
        kept.append(block)
    return kept


def parse_filing_html(html: str | bytes, *, min_section_chars: int = 200) -> list[Section]:
    """EDGAR 10-K HTML → Item sections."""
    blocks = drop_page_furniture(html_to_blocks(html))
    return split_items(blocks, min_section_chars=min_section_chars)


def parse_filing_text(text: str, *, min_section_chars: int = 200) -> list[Section]:
    """Plain-text 10-K (e.g. from a PDF) → Item sections. Tables are not recovered."""
    blocks = drop_page_furniture(text_to_blocks(text))
    return split_items(blocks, min_section_chars=min_section_chars)
