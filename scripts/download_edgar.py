"""Download 10-K filings (and optionally XBRL companyfacts) from SEC EDGAR.

    SEC_USER_AGENT="Your Name you@example.com" python scripts/download_edgar.py
    python scripts/download_edgar.py --tickers AAPL MSFT --count 2 --companyfacts

For each ticker: look up the CIK in company_tickers.json, list filings from the submissions API,
and save the primary document of the latest ``--count`` 10-Ks (amendments excluded) as
``TICKER_FY2024_10-K.htm`` with a ``.meta.json`` sidecar. Files already on disk are skipped.

SEC asks automated clients to send a User-Agent with a name and email address and to stay at or
under 10 requests per second: https://www.sec.gov/os/accessing-edgar-data
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from finrag.config import get_settings
from finrag.schemas import FilingMeta

logger = logging.getLogger("download_edgar")

# "TICKER:CIK" pins a CIK. SEC's ticker list maps XOM to a newer registrant (CIK 2115436) that
# has no 10-K yet; ExxonMobil's annual reports are filed under its long-standing CIK 34088.
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "JPM", "XOM:34088", "JNJ", "TSLA", "WMT", "KO",
]  # fmt: skip
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
RETRY_STATUSES = {429, 500, 502, 503, 504}


class RateLimiter:
    """Spaces calls at least ``1 / per_second`` seconds apart."""

    def __init__(
        self,
        per_second: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval = 1.0 / per_second
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        now = self._clock()
        if self._last is not None:
            remaining = self._last + self.interval - now
            if remaining > 0:
                self._sleep(remaining)
                now += remaining
        self._last = now


class EdgarClient:
    """Rate-limited GETs with retries and exponential backoff on 429 and 5xx."""

    def __init__(
        self,
        user_agent: str,
        *,
        per_second: float = 10.0,
        max_retries: int = 4,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client or httpx.Client(timeout=60.0, follow_redirects=True)
        self._headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
        self._limiter = RateLimiter(per_second, clock=clock, sleep=sleep)
        self._sleep = sleep
        self._max_retries = max_retries

    def get(self, url: str) -> httpx.Response:
        for attempt in range(self._max_retries + 1):
            self._limiter.wait()
            response = self._client.get(url, headers=self._headers)
            if response.status_code not in RETRY_STATUSES or attempt == self._max_retries:
                response.raise_for_status()
                return response
            delay = min(2.0**attempt, 30.0)
            logger.warning("%s → %d; retrying in %.0fs", url, response.status_code, delay)
            self._sleep(delay)
        raise AssertionError("unreachable")

    def get_json(self, url: str) -> Any:
        return self.get(url).json()


@dataclass(frozen=True)
class FilingRef:
    cik: int
    form: str
    accession_number: str
    filing_date: date
    report_date: date
    primary_document: str

    @property
    def fiscal_year(self) -> int:
        return fiscal_year_for(self.report_date)

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(
            cik=self.cik,
            accession=self.accession_number.replace("-", ""),
            document=self.primary_document,
        )


def fiscal_year_for(period_end: date) -> int:
    """Fiscal year named by the period end. A 52/53-week year that ends in the first week of
    January belongs to the previous year (it is that year's December close)."""
    if period_end.month == 1 and period_end.day <= 7:
        return period_end.year - 1
    return period_end.year


# iXBRL primary documents are named like "xom-20251231.htm"; the date is the period end.
_DOC_PERIOD = re.compile(r"(?<!\d)((?:19|20)\d{2})(\d{2})(\d{2})(?!\d)")


def _period_from_document(document: str) -> date | None:
    m = _DOC_PERIOD.search(document)
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def filings_from_table(table: dict[str, list[Any]], cik: int) -> tuple[list[FilingRef], int]:
    """Original 10-Ks in one submissions table (the ``recent`` block or an older page).

    Returns the filings and how many 10-K rows had to be skipped for lack of a period date.
    When ``reportDate`` is blank, the period is read from an iXBRL document name instead.
    """
    refs: list[FilingRef] = []
    skipped = 0
    for form, accession, filed, period, document in zip(
        table["form"],
        table["accessionNumber"],
        table["filingDate"],
        table["reportDate"],
        table["primaryDocument"],
        strict=True,
    ):
        if form != "10-K":
            continue
        period_end = date.fromisoformat(period) if period else _period_from_document(document)
        if period_end is None or not document:
            skipped += 1
            continue
        refs.append(
            FilingRef(
                cik=cik,
                form=form,
                accession_number=accession,
                filing_date=date.fromisoformat(filed),
                report_date=period_end,
                primary_document=document,
            )
        )
    return refs, skipped


def choose_10ks(
    refs: list[FilingRef], *, count: int = 2, fiscal_years: set[int] | None = None
) -> list[FilingRef]:
    """Newest first, at most one per fiscal year (the latest filing for that year wins)."""
    by_year: dict[int, FilingRef] = {}
    for ref in sorted(refs, key=lambda r: (r.report_date, r.filing_date), reverse=True):
        by_year.setdefault(ref.fiscal_year, ref)
    chosen = sorted(by_year.values(), key=lambda r: r.report_date, reverse=True)
    if fiscal_years:
        return [r for r in chosen if r.fiscal_year in fiscal_years]
    return chosen[:count]


def select_10k_filings(
    submissions: dict[str, Any],
    cik: int,
    *,
    count: int = 2,
    fiscal_years: set[int] | None = None,
) -> list[FilingRef]:
    """Latest original 10-Ks (no 10-K/A) from the ``recent`` block only."""
    refs, _ = filings_from_table(submissions["filings"]["recent"], cik)
    return choose_10ks(refs, count=count, fiscal_years=fiscal_years)


def find_10ks(
    client: EdgarClient,
    submissions: dict[str, Any],
    cik: int,
    *,
    count: int = 2,
    fiscal_years: set[int] | None = None,
) -> tuple[list[FilingRef], str]:
    """Like :func:`select_10k_filings`, but also reads older history pages until enough 10-Ks
    are found. Frequent filers (banks issue thousands of prospectus supplements a year) push
    last year's 10-K out of the ``recent`` block. Returns the filings and a short diagnosis."""
    wanted = len(fiscal_years) if fiscal_years else count
    refs, skipped = filings_from_table(submissions["filings"]["recent"], cik)
    rows = len(submissions["filings"]["recent"]["form"])
    pages = submissions["filings"].get("files", [])
    pages_read = 0
    chosen = choose_10ks(refs, count=count, fiscal_years=fiscal_years)
    for page in pages:
        if len(chosen) >= wanted:
            break
        table = client.get_json(SUBMISSIONS_PAGE_URL.format(name=page["name"]))
        page_refs, page_skipped = filings_from_table(table, cik)
        refs += page_refs
        skipped += page_skipped
        rows += len(table["form"])
        pages_read += 1
        chosen = choose_10ks(refs, count=count, fiscal_years=fiscal_years)
    diagnosis = (
        f"found {len(chosen)} of {wanted} 10-K(s) among {rows} filings "
        f"({len(refs)} original 10-Ks; read {pages_read} of {len(pages)} older history pages; "
        f"{skipped} 10-K rows skipped for lack of a period date)"
    )
    return chosen, diagnosis


def lookup_ciks(client: EdgarClient) -> dict[str, tuple[int, str]]:
    """Ticker → (CIK, company title) from SEC's company_tickers.json."""
    data = client.get_json(TICKERS_URL)
    return {row["ticker"].upper(): (int(row["cik_str"]), row["title"]) for row in data.values()}


def download(
    client: EdgarClient,
    tickers: Sequence[str],
    out_dir: Path,
    *,
    count: int = 2,
    fiscal_years: set[int] | None = None,
    companyfacts: bool = False,
) -> list[Path]:
    """Download filings; return the paths of filings now on disk (new or already there)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ciks = lookup_ciks(client)
    saved: list[Path] = []
    for entry in tickers:
        ticker, _, pinned = entry.upper().partition(":")
        if pinned:
            cik, title = int(pinned), ciks.get(ticker, (0, ""))[1]
            if ticker in ciks and ciks[ticker][0] != cik:
                logger.info("%s: using CIK %d instead of %d", ticker, cik, ciks[ticker][0])
        elif ticker in ciks:
            cik, title = ciks[ticker]
        else:
            logger.error(
                "%s: not in company_tickers.json, skipped (pin one as %s:CIK)", ticker, ticker
            )
            continue
        submissions = client.get_json(SUBMISSIONS_URL.format(cik=cik))
        company = submissions.get("name") or title
        refs, diagnosis = find_10ks(
            client, submissions, cik, count=count, fiscal_years=fiscal_years
        )
        wanted = len(fiscal_years) if fiscal_years else count
        log = logger.error if len(refs) < wanted else logger.info
        log("%s (CIK %d): %s", ticker, cik, diagnosis)
        for ref in refs:
            meta = FilingMeta(
                company=company,
                ticker=ticker,
                fiscal_year=ref.fiscal_year,
                form=ref.form,
                cik=cik,
                filing_date=ref.filing_date,
                report_date=ref.report_date,
                accession_number=ref.accession_number,
                source_url=ref.url,
            )
            doc_path = out_dir / f"{meta.doc_id}.htm"
            meta_path = out_dir / f"{meta.doc_id}.meta.json"
            if doc_path.exists() and meta_path.exists():
                logger.info("%s: already downloaded", meta.doc_id)
            else:
                logger.info("%s: downloading %s", meta.doc_id, ref.url)
                doc_path.write_bytes(client.get(ref.url).content)
                meta_path.write_text(meta.model_dump_json(indent=2) + "\n", encoding="utf-8")
            saved.append(doc_path)

        if companyfacts:
            facts_path = out_dir / f"{ticker}_companyfacts.json"
            if not facts_path.exists():
                facts = client.get_json(COMPANYFACTS_URL.format(cik=cik))
                facts_path.write_text(json.dumps(facts), encoding="utf-8")
    return saved


def main(argv: Sequence[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--tickers", nargs="+", default=DEFAULT_TICKERS, help="tickers, or TICKER:CIK"
    )
    parser.add_argument("--count", type=int, default=2, help="latest N 10-Ks per ticker")
    parser.add_argument(
        "--fiscal-years", type=int, nargs="+", help="exact fiscal years (overrides --count)"
    )
    parser.add_argument("--out", type=Path, default=settings.raw_dir)
    parser.add_argument("--companyfacts", action="store_true", help="also save XBRL facts")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )
    user_agent = settings.sec_user_agent
    if not user_agent or "@" not in user_agent:
        print(
            'Set SEC_USER_AGENT to "Your Name your@email.com" (SEC requires a contact email).',
            file=sys.stderr,
        )
        return 2

    client = EdgarClient(user_agent, per_second=settings.sec_max_requests_per_second)
    saved = download(
        client,
        args.tickers,
        args.out,
        count=args.count,
        fiscal_years=set(args.fiscal_years) if args.fiscal_years else None,
        companyfacts=args.companyfacts,
    )
    print(f"{len(saved)} filings in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
