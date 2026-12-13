from __future__ import annotations

import pytest

from finrag.ingest.edgar import (
    _merge_cells,
    drop_page_furniture,
    html_to_blocks,
    match_item_heading,
    parse_filing_html,
    parse_filing_text,
    split_items,
)
from finrag.schemas import Section, TextBlock


def _by_item(sections: list[Section]) -> dict[str, Section]:
    return {s.item: s for s in sections}


def _all_text(sections: list[Section]) -> str:
    return "\n".join(b.text for s in sections for b in s.blocks)


# --- the EDGAR-style fixture ------------------------------------------------------------------


def test_fixture_parses_into_expected_items(edgar_fixture_html: str) -> None:
    sections = parse_filing_html(edgar_fixture_html)
    # 1B ("None.") is shorter than min_section_chars and is dropped like a TOC entry.
    assert [s.item for s in sections] == ["1", "1A", "7", "8"]
    assert [s.title for s in sections] == [
        "Business",
        "Risk Factors",
        "MD&A",
        "Financial Statements",
    ]


def test_hidden_xbrl_header_scripts_and_styles_are_removed(edgar_fixture_html: str) -> None:
    text = "\n".join(b.text for b in html_to_blocks(edgar_fixture_html))
    for leaked in ("SECRET_HEADER", "SCRIPT_TEXT", "color: red", "fixture</title>"):
        assert leaked not in text


def test_table_of_contents_hits_are_skipped(edgar_fixture_html: str) -> None:
    item1 = _by_item(parse_filing_html(edgar_fixture_html))["1"]
    assert item1.blocks[0].text.startswith("Fixture Corp. makes industrial valves")


def test_cross_reference_does_not_start_a_section(edgar_fixture_html: str) -> None:
    risk = _by_item(parse_filing_html(edgar_fixture_html))["1A"]
    assert risk.blocks[0].text == "Item 8 of this Form 10-K contains the audited statements."


def test_running_header_continues_the_open_item(edgar_fixture_html: str) -> None:
    mdna = _by_item(parse_filing_html(edgar_fixture_html))["7"]
    assert any("TEXT_AFTER_RUNNING_HEADER" in b.text for b in mdna.blocks)
    assert not any("(continued)" in b.text for b in mdna.blocks)


def test_part_lines_are_dropped(edgar_fixture_html: str) -> None:
    text = _all_text(parse_filing_html(edgar_fixture_html))
    assert "PART I" not in text.split("\n")
    assert "PART II" not in text.split("\n")


def test_tables_render_as_pipe_rows_with_split_cells_glued(edgar_fixture_html: str) -> None:
    mdna = _by_item(parse_filing_html(edgar_fixture_html))["7"]
    tables = [b for b in mdna.blocks if b.kind == "table"]
    assert len(tables) == 1
    assert tables[0].rows == [
        "2024 | 2023",
        "Valves | 1,187.4 | 1,140.0",
        "Other income (expense), net | (12) | (9)",
        "Gross margin | 31.5% | 30.1%",
    ]
    # The units line stays as the paragraph right above the table (the chunker's caption).
    index = mdna.blocks.index(tables[0])
    assert mdna.blocks[index - 1].text == "(in millions)"


def test_nbsp_and_curly_quotes_are_normalised(edgar_fixture_html: str) -> None:
    text = _all_text(parse_filing_html(edgar_fixture_html))
    assert "\u00a0" not in text
    assert "\u2019" not in text


# --- headings ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Item 7. Management's Discussion", ("7", "Management's Discussion")),
        ("ITEM 1A. RISK FACTORS", ("1A", "RISK FACTORS")),
        ("ITEM 1A RISK FACTORS", ("1A", "RISK FACTORS")),
        ("Item 1 Business", ("1", "Business")),
        ("Item 1 Cybersecurity", ("1", "Cybersecurity")),
        ("Item 1C. Cybersecurity", ("1C", "Cybersecurity")),
        ("Item 7A: Quantitative Disclosures", ("7A", "Quantitative Disclosures")),
        ("Item 1B.", ("1B", "")),
        ("PART II, Item 5. Market for Common Equity", ("5", "Market for Common Equity")),
        ("Items 1 and 2. Business and Properties", ("1", "Business and Properties")),
        ("Item 8 - Financial Statements", ("8", "Financial Statements")),
        ('Item 9B. "Other Information"', ("9B", '"Other Information"')),
    ],
)  # fmt: skip
def test_match_item_heading(text: str, expected: tuple[str, str]) -> None:
    assert match_item_heading(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Item 8 of this Form 10-K contains the statements.",
        "Item 99. Not a real item",
        "See Item 7. Management's Discussion",
        "Item 7. " + "Very long heading text " * 20,
        "Itemized deductions",
    ],
)
def test_non_headings(text: str) -> None:
    assert match_item_heading(text) is None


# --- tables -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        (["Revenue", "$", "391,035", "", "$", "383,285"], ["Revenue", "391,035", "383,285"]),
        (["Other", "(1,234", ")", "(9", ")"], ["Other", "(1,234)", "(9)"]),
        (["Margin", "12.3", "%"], ["Margin", "12.3%"]),
        (["Loss", "(", "45", ")"], ["Loss", "(45)"]),
        (["Cash", "$ 1,210"], ["Cash", "$1,210"]),
        (["", "", ""], []),
    ],
)
def test_merge_cells(cells: list[str], expected: list[str]) -> None:
    assert _merge_cells(cells) == expected


def test_layout_tables_become_text() -> None:
    html = "<table><tr><td><b>ITEM 7.</b></td><td><b>MD&amp;A</b></td></tr></table><p>Body.</p>"
    assert html_to_blocks(html) == [
        TextBlock(kind="text", text="ITEM 7. MD&A"),
        TextBlock(kind="text", text="Body."),
    ]


def test_single_column_tables_become_text() -> None:
    html = "<table><tr><td>First line.</td></tr><tr><td>Second line.</td></tr></table>"
    assert [b.kind for b in html_to_blocks(html)] == ["text", "text"]


def test_inline_tags_do_not_split_paragraphs() -> None:
    html = "<p>Revenue was <ix:nonFraction>4,812</ix:nonFraction> <span>million</span>.</p>"
    assert html_to_blocks(html) == [TextBlock(kind="text", text="Revenue was 4,812 million.")]


# --- sectioning rules -------------------------------------------------------------------------


def test_longest_occurrence_wins() -> None:
    long_text = "Real business description. " * 20
    blocks = [
        TextBlock(kind="text", text="Item 1. Business"),
        TextBlock(kind="text", text="Short TOC-ish text that is still a bit longer. " * 5),
        TextBlock(kind="text", text="Item 2. Properties"),
        TextBlock(kind="text", text="We own a plant. " * 15),
        TextBlock(kind="text", text="Item 1. Business"),
        TextBlock(kind="text", text=long_text),
    ]
    sections = _by_item(split_items(blocks))
    assert sections["1"].blocks[0].text == long_text


def test_heading_title_on_next_line_is_consumed() -> None:
    blocks = [
        TextBlock(kind="text", text="ITEM 7."),
        TextBlock(kind="text", text="MANAGEMENT'S DISCUSSION AND ANALYSIS"),
        TextBlock(kind="text", text="Revenue rose. " * 20),
    ]
    (section,) = split_items(blocks)
    assert section.item == "7"
    assert section.blocks[0].text.startswith("Revenue rose.")


def test_no_headings_falls_back_to_full_document() -> None:
    sections = parse_filing_html("<p>Just a letter to shareholders.</p><p>Revenue grew.</p>")
    assert [s.item for s in sections] == ["full"]
    assert [b.text for b in sections[0].blocks] == [
        "Just a letter to shareholders.",
        "Revenue grew.",
    ]


def test_min_section_chars_is_configurable(edgar_fixture_html: str) -> None:
    sections = parse_filing_html(edgar_fixture_html, min_section_chars=0)
    assert "1B" in [s.item for s in sections]


def test_empty_document() -> None:
    assert parse_filing_html("<html><body></body></html>") == []


def test_plain_text_filing() -> None:
    text = (
        "Cover page\nItem 1. Business\n" + "We make valves. " * 20 + "\n"
        "Item 7. Management's Discussion and Analysis\n" + "Revenue grew 4%. " * 20
    )
    assert [s.item for s in parse_filing_text(text)] == ["1", "7"]


# --- regressions found on real EDGAR filings --------------------------------------------------


def test_ixbrl_numbers_split_across_tags_stay_whole() -> None:
    # Apple/JPM style: digits and parentheses split over inline tags inside one cell.
    html = (
        "<table>"
        "<tr><td>Item</td><td>2025</td><td>2024</td></tr>"
        "<tr><td>Other income/(expense), net</td>"
        "<td><span>(</span><ix:nonFraction>3</ix:nonFraction><span>21</span><span>)</span></td>"
        "<td><span>2</span><span>69</span></td></tr>"
        "<tr><td>Effective <span>September 1</span><span>6, 202</span><span>5</span></td>"
        "<td>( 1,234 )</td><td>12.3 %</td></tr>"
        "<tr><td>Line one<br/>line two</td><td>1</td><td>2</td></tr>"
        "</table>"
    )
    (table,) = html_to_blocks(html)
    assert table.rows == [
        "Item | 2025 | 2024",
        "Other income/(expense), net | (321) | 269",
        "Effective September 16, 2025 | (1,234) | 12.3%",
        "Line one line two | 1 | 2",
    ]


def _attached_report_blocks(item7_body: str) -> list[TextBlock]:
    """A JPM/NVDA-style 10-K: Items 7 and 8 point to a report attached after Item 15."""
    t = lambda text: TextBlock(kind="text", text=text)  # noqa: E731
    return [
        t("Item 1. Business"),
        t("We are a bank. " * 20),
        t("Item 7. Management's Discussion and Analysis"),
        t(item7_body),
        t("Item 8. Financial Statements and Supplementary Data"),
        t("The Consolidated Financial Statements appear on pages 162-314 of this report."),
        t("Item 9A. Controls and Procedures"),
        t("Controls are effective. " * 10),
        t("Item 15. Exhibits, Financial Statement Schedules"),
        t("The financial statements listed in Item 8 are set forth commencing on page 162."),
        t("Management's discussion and analysis"),
        t("Net revenue was $182.4 billion in 2025. " * 10),
        t("Management's discussion and analysis"),  # running page header
        t("Net interest income rose 3%. " * 10),
        t("Report of Independent Registered Public Accounting Firm"),
        t("We have audited the consolidated balance sheets. " * 10),
        t("Consolidated balance sheets"),
        TextBlock(kind="table", text="Item | 2025 | 2024\nTotal assets | 4,002 | 3,875"),
        t("Exhibit Index"),
        t("3.1 Restated Certificate of Incorporation. " * 10),
    ]


def test_attached_annual_report_becomes_items_7_and_8() -> None:
    pointer = "MD&A appears on pages 46-160 of the Annual Report."
    sections = _by_item(split_items(_attached_report_blocks(pointer)))
    assert list(sections) == ["1", "7", "8", "9A", "15"]
    item7 = [b.text for b in sections["7"].blocks]
    assert item7[0].startswith("Net revenue was $182.4 billion")
    assert "Management's discussion and analysis" not in item7  # page headers dropped
    item8 = [b.text for b in sections["8"].blocks]
    assert item8[0] == "Report of Independent Registered Public Accounting Firm"
    assert "Consolidated balance sheets" in item8  # statement titles kept as captions
    assert sections["15"].blocks[0].text == "Exhibit Index"


def test_real_item_7_is_not_replaced_by_an_attached_heading() -> None:
    real_mdna = "Revenue grew 12% on strong demand for our products. " * 60
    sections = _by_item(split_items(_attached_report_blocks(real_mdna)))
    assert sections["7"].blocks[0].text == real_mdna


def test_page_furniture_is_dropped_but_real_repeats_and_headings_stay() -> None:
    t = lambda text: TextBlock(kind="text", text=text)  # noqa: E731
    blocks: list[TextBlock] = []
    for page in range(1, 26):  # 25 pages, each with a header, footer and page number
        blocks += [
            t("Management's discussion and analysis"),  # running header, but an anchor
            t(f"Revenue was ${page}.0 billion on page {page}. " * 3),
            t("partially offset by") if page <= 10 else t("Costs rose."),  # real text, 10x
            t("•"),
            t(f"JPMorgan Chase & Co./2025 Form 10-K {page}"),
            t(str(page)),
            t("Table of Contents"),
        ]
    blocks.append(t("Item 8. Financial Statements"))
    kept = [b.text for b in drop_page_furniture(blocks)]
    assert not any("Form 10-K" in k for k in kept)
    assert not any(k in {"•", "Table of Contents"} or k.isdigit() for k in kept)
    assert kept.count("partially offset by") == 10
    assert kept.count("Management's discussion and analysis") == 25
    assert kept[-1] == "Item 8. Financial Statements"
    tables = [TextBlock(kind="table", text="Item | 2025\n1 | 2")] * 30
    assert drop_page_furniture(tables) == tables  # tables are never furniture
