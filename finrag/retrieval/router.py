"""Query routing: which companies and fiscal years a question is about.

Tickers drive a hard filter (search only that company's chunks); fiscal years drive a soft boost.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

# Legal suffixes and filler dropped from SEC company names: "AMAZON COM INC" → "amazon".
_NAME_NOISE = {"inc", "corp", "corporation", "co", "company", "ltd", "plc", "llc", "com", "the"}
# Forms a company name doesn't produce by itself.
EXTRA_ALIASES: dict[str, list[str]] = {
    "JPM": ["jp morgan", "jpmorganchase"],
    "JNJ": ["j&j"],
    "XOM": ["exxonmobil"],
}
_MIN_FIRST_WORD = 4  # "Bluefin Freight Corp." also answers to "Bluefin"; "Co" would not

# "FY24", "FY 2024", "FY'24", "fiscal 2023", "fiscal year 2024".
_FISCAL_YEAR = re.compile(r"\bf(?:iscal\s+(?:year\s+)?|y\s?'?)(\d{4}|\d{2})\b", re.IGNORECASE)
_PLAIN_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_UPPER_TOKEN = re.compile(r"(?<![A-Za-z0-9])\$?([A-Z]{1,5})(?![A-Za-z0-9])")


@dataclass(frozen=True)
class QueryIntent:
    tickers: list[str] = field(default_factory=list)
    fiscal_years: list[int] = field(default_factory=list)


def company_aliases(company: str) -> list[str]:
    """Lower-case names a question may use for a company.

    >>> company_aliases("JPMORGAN CHASE & CO")
    ['jpmorgan chase', 'jpmorgan']
    """
    words = re.sub(r"[^a-z0-9&\s]", " ", company.lower()).split()
    while words and words[-1] in _NAME_NOISE | {"&"}:
        words.pop()  # "... CHASE & CO" → "jpmorgan chase"
    words = [w for w in words if w not in _NAME_NOISE]
    if not words:
        return []
    aliases = [" ".join(words)]
    if len(words) > 1 and len(words[0]) >= _MIN_FIRST_WORD:
        aliases.append(words[0])
    return aliases


def _alias_pattern(alias: str) -> re.Pattern[str]:
    # Words may be joined by spaces, hyphens or nothing: "coca cola" ~ "Coca-Cola" ~ "cocacola".
    body = r"[\s\-]*".join(re.escape(w) for w in alias.split())
    return re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9])", re.IGNORECASE)


def parse_fiscal_years(query: str) -> list[int]:
    """All fiscal years mentioned: "FY24" → 2024, "fiscal 2023" → 2023, "2025" → 2025."""
    years = {int(y) if len(y) == 4 else 2000 + int(y) for y in _FISCAL_YEAR.findall(query)}
    years.update(int(y) for y in _PLAIN_YEAR.findall(query))
    return sorted(years)


def strip_years(query: str) -> str:
    """Remove fiscal-year expressions: "EPS in FY24 and fiscal 2023" → "EPS in  and "."""
    return _PLAIN_YEAR.sub("", _FISCAL_YEAR.sub("", query))


class QueryRouter:
    """Detects tickers and company names known to the index, and fiscal years."""

    def __init__(self, companies: Iterable[tuple[str, str]]) -> None:
        """``companies``: (ticker, company name) pairs, e.g. from the indexed chunks."""
        self.tickers: set[str] = set()
        self._patterns: list[tuple[re.Pattern[str], str]] = []
        for ticker, company in sorted(set(companies)):
            self.tickers.add(ticker)
            for alias in [*company_aliases(company), *EXTRA_ALIASES.get(ticker, [])]:
                self._patterns.append((_alias_pattern(alias), ticker))

    def parse(self, query: str) -> QueryIntent:
        found: list[str] = []
        for m in _UPPER_TOKEN.finditer(query):  # tickers must be written in capitals
            if m.group(1) in self.tickers and m.group(1) not in found:
                found.append(m.group(1))
        for pattern, ticker in self._patterns:
            if ticker not in found and pattern.search(query):
                found.append(ticker)
        return QueryIntent(tickers=found, fiscal_years=parse_fiscal_years(query))
