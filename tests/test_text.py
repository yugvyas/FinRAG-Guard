from __future__ import annotations

import pytest

from finrag.text import (
    expand_abbreviations,
    extract_citations,
    is_table_row,
    normalize_text,
    split_sentences,
    stem,
    tokenize,
)

# --- normalize_text ---------------------------------------------------------------------------


def test_normalize_maps_nbsp_curly_quotes_and_dashes() -> None:
    raw = "Apple\u00a0Inc.\u2019s \u201cServices\u201d grew \u2014 a lot\u2212ish"
    assert normalize_text(raw) == 'Apple Inc.\'s "Services" grew - a lot-ish'


def test_normalize_collapses_spaces_but_keeps_line_structure() -> None:
    raw = "  Revenue  |  391,035 \n\n\n\nNet   income\t| 93,736  "
    assert normalize_text(raw) == "Revenue | 391,035\n\nNet income | 93,736"


# --- split_sentences --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Revenue was $1.2 billion in fiscal 2024. Margin rose to 46.2%.",
            ["Revenue was $1.2 billion in fiscal 2024.", "Margin rose to 46.2%."],
        ),
        (
            "Apple Inc. reported record Services revenue. It grew 13%.",
            ["Apple Inc. reported record Services revenue.", "It grew 13%."],
        ),
        (
            "Sales in the U.S. increased 5%. Sales in Europe fell.",
            ["Sales in the U.S. increased 5%.", "Sales in Europe fell."],
        ),
        (
            "See Note No. 4 for details. Diluted EPS was $6.08.",
            ["See Note No. 4 for details.", "Diluted EPS was $6.08."],
        ),
        (
            "Costs, e.g. freight, rose approx. three times. Did margins fall? Yes!",
            ["Costs, e.g. freight, rose approx. three times.", "Did margins fall?", "Yes!"],
        ),
        (
            "Revenue was 391,035 million. 2023 revenue was 383,285 million.",
            ["Revenue was 391,035 million.", "2023 revenue was 383,285 million."],
        ),
        (
            'The CEO said "demand was strong." Revenue rose.',
            ['The CEO said "demand was strong."', "Revenue rose."],
        ),
        (
            "Signed by John A. Smith. He is the CFO.",
            ["Signed by John A. Smith.", "He is the CFO."],
        ),
        ("Revenue rose in Item 7. MD&A covers it.", ["Revenue rose in Item 7.", "MD&A covers it."]),
    ],
)
def test_split_sentences_is_finance_safe(text: str, expected: list[str]) -> None:
    assert split_sentences(text) == expected


def test_citations_stay_with_their_sentence() -> None:
    text = "Services revenue was $96.2 billion [1]. It grew 13% [2, 3]. Margin rose.[4] Done."
    assert split_sentences(text) == [
        "Services revenue was $96.2 billion [1].",
        "It grew 13% [2, 3].",
        "Margin rose.[4]",
        "Done.",
    ]


def test_table_rows_are_their_own_sentences() -> None:
    text = (
        "The following table shows net sales.\n"
        "Category | 2024 | 2023\n"
        "Services | 96,169 | 85,200\n"
        "Total net sales were higher.\n"
        "This continued a trend."
    )
    assert split_sentences(text) == [
        "The following table shows net sales.",
        "Category | 2024 | 2023",
        "Services | 96,169 | 85,200",
        "Total net sales were higher.",
        "This continued a trend.",
    ]


def test_wrapped_prose_lines_are_rejoined() -> None:
    text = "Net sales increased due to\nhigher Services revenue.\n\nA new paragraph."
    assert split_sentences(text) == [
        "Net sales increased due to higher Services revenue.",
        "A new paragraph.",
    ]


def test_split_sentences_empty() -> None:
    assert split_sentences("") == []
    assert split_sentences("   \n\n ") == []


def test_is_table_row() -> None:
    assert is_table_row("Revenue | 391,035 | 383,285")
    assert not is_table_row("Revenue was 391,035.")
    assert not is_table_row("|")


# --- tokenize ---------------------------------------------------------------------------------


def test_tokenize_numbers_and_finance_words() -> None:
    assert tokenize("MD&A: Revenue of $391,035 (1,234) rose 12.3% vs. non-GAAP") == [
        "md&a",
        "revenue",
        "of",
        "391035",
        "1234",
        "rose",
        "12.3",
        "vs",
        "non-gaap",
    ]


def test_tokenize_drop_stopwords() -> None:
    assert tokenize("The revenue of the company", drop_stopwords=True) == ["revenue", "company"]


# --- extract_citations ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sentence", "clean", "cited"),
    [
        ("Revenue rose 8% [1].", "Revenue rose 8%.", [1]),
        ("Revenue rose 8% [1][3].", "Revenue rose 8%.", [1, 3]),
        ("Revenue rose 8% [2, 1] and [2].", "Revenue rose 8% and.", [2, 1]),
        ("No citation here.", "No citation here.", []),
    ],
)
def test_extract_citations(sentence: str, clean: str, cited: list[int]) -> None:
    assert extract_citations(sentence) == (clean, cited)


@pytest.mark.parametrize(
    "variants",
    [
        ["employ", "employed", "employee", "employees", "employs"],
        ["increase", "increased", "increases", "increasing"],
        ["company", "companies"],
        ["grow", "growing", "grows"],
        ["plan", "planned", "plans"],
        ["operate", "operating", "operated"],
    ],
)
def test_stem_maps_variants_together(variants: list[str]) -> None:
    assert len({stem(v) for v in variants}) == 1


@pytest.mark.parametrize(
    "token", ["aws", "gas", "q4", "2024", "93736", "business", "analysis", "status"]
)
def test_stem_leaves_short_tokens_numbers_and_ss_us_is_alone(token: str) -> None:
    assert stem(token) == token


def test_tokenize_stems_only_when_asked() -> None:
    assert tokenize("Employees increased", drop_stopwords=True) == ["employees", "increased"]
    assert tokenize("Employees increased", drop_stopwords=True, stem_words=True) == [
        "employ",
        "increas",
    ]


def test_tokenize_drops_possessive_s() -> None:
    assert tokenize("Apple's and Northwind's revenue") == ["apple", "and", "northwind", "revenue"]


@pytest.mark.parametrize(
    ("a", "b"),
    [("grow", "grew"), ("rise", "rose"), ("rising", "rose"), ("fall", "fell"), ("pay", "paid"),
     ("make", "made"), ("sale", "sales"), ("rate", "rated")],
)  # fmt: skip
def test_stem_handles_irregular_and_short_e_verbs(a: str, b: str) -> None:
    assert stem(a) == stem(b)


@pytest.mark.parametrize(
    ("query", "expanded"),
    [
        ("Apple diluted EPS in FY24", "Apple diluted EPS (earnings per share) in FY24"),
        ("R&D and SG&A",
         "R&D (research and development) and SG&A (selling, general and administrative)"),
        ("capex?", "capex (capital expenditures)?"),
        ("steps and R&D-related costs", "steps and R&D-related costs"),
    ],
)  # fmt: skip
def test_expand_abbreviations(query: str, expanded: str) -> None:
    assert expand_abbreviations(query) == expanded
