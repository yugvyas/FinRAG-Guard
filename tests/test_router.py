from __future__ import annotations

import pytest

from finrag.retrieval.router import QueryRouter, company_aliases, parse_fiscal_years

COMPANIES = [
    ("AAPL", "Apple Inc."),
    ("AMZN", "AMAZON COM INC"),
    ("JNJ", "JOHNSON & JOHNSON"),
    ("JPM", "JPMORGAN CHASE & CO"),
    ("KO", "COCA COLA CO"),
    ("MSFT", "MICROSOFT CORP"),
    ("NVDA", "NVIDIA CORP"),
    ("TSLA", "Tesla, Inc."),
    ("WMT", "Walmart Inc."),
    ("XOM", "EXXON MOBIL CORP"),
    ("NWRB", "Northwind Robotics Inc."),
]


@pytest.fixture(scope="module")
def router() -> QueryRouter:
    return QueryRouter(COMPANIES)


@pytest.mark.parametrize(
    ("company", "aliases"),
    [
        ("Apple Inc.", ["apple"]),
        ("AMAZON COM INC", ["amazon"]),
        ("JPMORGAN CHASE & CO", ["jpmorgan chase", "jpmorgan"]),
        ("COCA COLA CO", ["coca cola", "coca"]),
        ("JOHNSON & JOHNSON", ["johnson & johnson", "johnson"]),
        ("EXXON MOBIL CORP", ["exxon mobil", "exxon"]),
        ("Tesla, Inc.", ["tesla"]),
        ("Northwind Robotics Inc.", ["northwind robotics", "northwind"]),
    ],
)
def test_company_aliases(company: str, aliases: list[str]) -> None:
    assert company_aliases(company) == aliases


@pytest.mark.parametrize(
    ("query", "tickers"),
    [
        ("How did Apple's services revenue change?", ["AAPL"]),
        ("What is AAPL's gross margin?", ["AAPL"]),
        ("Coca-Cola concentrate sales", ["KO"]),
        ("How much did KO earn?", ["KO"]),
        ("ExxonMobil upstream earnings", ["XOM"]),
        ("Exxon Mobil refining margins", ["XOM"]),
        ("JPMorganChase net interest income", ["JPM"]),
        ("J&J talc litigation", ["JNJ"]),
        ("Johnson & Johnson MedTech sales", ["JNJ"]),
        ("Compare Microsoft and NVIDIA data center revenue", ["MSFT", "NVDA"]),
        ("Which retailer grew fastest?", []),
        ("Is it ok to compare margins?", []),  # lower-case "ok"/"it" are not tickers
        ("Did AMZN or Walmart have more stores?", ["AMZN", "WMT"]),
        ("Northwind robot sales", ["NWRB"]),
    ],
)
def test_detects_companies(router: QueryRouter, query: str, tickers: list[str]) -> None:
    assert sorted(router.parse(query).tickers) == sorted(tickers)


@pytest.mark.parametrize(
    ("query", "years"),
    [
        ("FY24 revenue", [2024]),
        ("FY 2024 revenue", [2024]),
        ("FY'23 revenue", [2023]),
        ("revenue in fiscal 2023", [2023]),
        ("fiscal year 2022 margin", [2022]),
        ("from 2024 to 2025", [2024, 2025]),
        ("FY2025 vs fiscal 2024", [2024, 2025]),
        ("revenue of 391,035 million", []),
        ("no year here", []),
    ],
)
def test_parse_fiscal_years(query: str, years: list[int]) -> None:
    assert parse_fiscal_years(query) == years


def test_strip_years() -> None:
    from finrag.retrieval.router import strip_years

    assert strip_years("EPS in FY24 vs fiscal 2023 and 2022").split() == ["EPS", "in", "vs", "and"]
