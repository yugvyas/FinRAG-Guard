"""Offline tests for scripts/download_edgar.py, using httpx.MockTransport instead of SEC."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

from finrag.schemas import FilingMeta

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "download_edgar.py"
UA = "Test Agent test@example.com"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("download_edgar", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["download_edgar"] = module
    spec.loader.exec_module(module)
    return module


dl = _load_script()


class FakeTime:
    """A clock that only moves when the code under test sleeps."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _submissions() -> dict[str, Any]:
    rows = [
        # form, accession, filed, period, document
        ("10-Q", "0000000001-25-000010", "2025-02-01", "2024-12-28", "q1.htm"),
        ("10-K", "0000000001-24-000123", "2024-11-01", "2024-09-28", "fy24.htm"),
        ("10-K/A", "0000000001-24-000200", "2024-12-15", "2024-09-28", "fy24a.htm"),
        ("8-K", "0000000001-24-000100", "2024-10-30", "", "pr.htm"),
        ("10-K", "0000000001-23-000106", "2023-11-03", "2023-09-30", "fy23.htm"),
        ("10-K", "0000000001-22-000108", "2022-10-28", "2022-09-24", "fy22.htm"),
    ]
    keys = ["form", "accessionNumber", "filingDate", "reportDate", "primaryDocument"]
    return {
        "name": "Example Corp",
        "filings": {"recent": {k: [r[i] for r in rows] for i, k in enumerate(keys)}},
    }


# --- pure helpers -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("period_end", "fiscal_year"),
    [
        (date(2024, 9, 28), 2024),  # Apple-style September year end
        (date(2025, 1, 26), 2025),  # NVIDIA: fiscal 2025 ends late January 2025
        (date(2025, 1, 31), 2025),  # Walmart: fiscal 2025 ends January 31, 2025
        (date(2021, 1, 2), 2020),  # 52/53-week year closing in the first days of January
        (date(2024, 12, 31), 2024),
    ],
)
def test_fiscal_year_for(period_end: date, fiscal_year: int) -> None:
    assert dl.fiscal_year_for(period_end) == fiscal_year


def test_select_latest_original_10ks() -> None:
    refs = dl.select_10k_filings(_submissions(), cik=1, count=2)
    assert [(r.fiscal_year, r.primary_document) for r in refs] == [
        (2024, "fy24.htm"),
        (2023, "fy23.htm"),
    ]
    assert refs[0].url == ("https://www.sec.gov/Archives/edgar/data/1/000000000124000123/fy24.htm")


def test_select_by_fiscal_year() -> None:
    refs = dl.select_10k_filings(_submissions(), cik=1, fiscal_years={2022})
    assert [r.primary_document for r in refs] == ["fy22.htm"]


def test_rate_limiter_spaces_calls() -> None:
    t = FakeTime()
    limiter = dl.RateLimiter(10.0, clock=t.clock, sleep=t.sleep)
    for _ in range(3):
        limiter.wait()
    assert t.sleeps == pytest.approx([0.1, 0.1])


# --- HTTP client ------------------------------------------------------------------------------


def _client(handler: Any, t: FakeTime | None = None, **kwargs: Any) -> Any:
    t = t or FakeTime()
    return dl.EdgarClient(
        UA,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=t.sleep,
        clock=t.clock,
        **kwargs,
    )


def test_client_sends_user_agent_and_retries_on_429() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(429 if len(calls) == 1 else 200, json={"ok": True})

    t = FakeTime()
    assert _client(handler, t).get_json("https://data.sec.gov/x.json") == {"ok": True}
    assert len(calls) == 2
    assert all(c.headers["User-Agent"] == UA for c in calls)
    assert 1.0 in t.sleeps  # first backoff


def test_client_gives_up_after_max_retries() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    with pytest.raises(httpx.HTTPStatusError):
        _client(handler, max_retries=2).get("https://data.sec.gov/x.json")
    assert calls == 3


def test_client_does_not_retry_404() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404)

    with pytest.raises(httpx.HTTPStatusError):
        _client(handler).get("https://www.sec.gov/missing")
    assert calls == 1


# --- end-to-end download ----------------------------------------------------------------------


class FakeSec:
    def __init__(self) -> None:
        self.paths: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.paths.append(path)
        if path == "/files/company_tickers.json":
            return httpx.Response(
                200, json={"0": {"cik_str": 1, "ticker": "EXMP", "title": "EXAMPLE CORP"}}
            )
        if path == "/submissions/CIK0000000001.json":
            return httpx.Response(200, json=_submissions())
        if path == "/api/xbrl/companyfacts/CIK0000000001.json":
            return httpx.Response(200, json={"facts": {}})
        if path.startswith("/Archives/edgar/data/1/"):
            return httpx.Response(200, content=f"<html>{path}</html>".encode())
        return httpx.Response(404)


def test_download_writes_filings_and_sidecars(tmp_path: Path) -> None:
    sec = FakeSec()
    saved = dl.download(_client(sec), ["exmp", "NOPE"], tmp_path, count=2, companyfacts=True)
    assert [p.name for p in saved] == ["EXMP_FY2024_10-K.htm", "EXMP_FY2023_10-K.htm"]
    assert "fy24.htm" in (tmp_path / "EXMP_FY2024_10-K.htm").read_text()

    meta = FilingMeta.model_validate_json((tmp_path / "EXMP_FY2024_10-K.meta.json").read_text())
    assert meta.company == "Example Corp"
    assert (meta.ticker, meta.fiscal_year, meta.cik) == ("EXMP", 2024, 1)
    assert meta.accession_number == "0000000001-24-000123"
    assert meta.report_date == date(2024, 9, 28)
    assert json.loads((tmp_path / "EXMP_companyfacts.json").read_text()) == {"facts": {}}


def test_download_skips_files_already_on_disk(tmp_path: Path) -> None:
    dl.download(_client(FakeSec()), ["EXMP"], tmp_path, count=2)
    sec = FakeSec()
    dl.download(_client(sec), ["EXMP"], tmp_path, count=2)
    assert not any(p.startswith("/Archives/") for p in sec.paths)


def test_main_requires_a_user_agent_with_email(monkeypatch: pytest.MonkeyPatch) -> None:
    from finrag.config import get_settings

    monkeypatch.setenv("SEC_USER_AGENT", "no email here")
    get_settings.cache_clear()
    try:
        assert dl.main(["--tickers", "AAPL"]) == 2
    finally:
        get_settings.cache_clear()


# --- older history pages and missing period dates ---------------------------------------------


def _table(rows: list[tuple[str, str, str, str, str]]) -> dict[str, list[str]]:
    keys = ["form", "accessionNumber", "filingDate", "reportDate", "primaryDocument"]
    return {k: [r[i] for r in rows] for i, k in enumerate(keys)}


def test_period_falls_back_to_ixbrl_document_name() -> None:
    table = _table(
        [
            ("10-K", "0000034088-26-000010", "2026-02-25", "", "xom-20251231.htm"),
            ("10-K", "0000034088-25-000011", "2025-02-26", "", "annual-report.htm"),
        ]
    )
    refs, skipped = dl.filings_from_table(table, cik=34088)
    assert [(r.fiscal_year, r.report_date) for r in refs] == [(2025, date(2025, 12, 31))]
    assert skipped == 1


def test_find_10ks_reads_older_pages_only_when_needed() -> None:
    recent = _table(
        [("424B2", f"0000019617-26-{i:06d}", "2026-03-01", "", "p.htm") for i in range(5)]
        + [("10-K", "0000019617-26-000001", "2026-02-13", "2025-12-31", "jpm-20251231.htm")]
    )
    older = _table(
        [("10-K", "0000019617-25-000002", "2025-02-14", "2024-12-31", "jpm-20241231.htm")]
    )
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        return httpx.Response(200, json=older)

    submissions = {
        "filings": {"recent": recent, "files": [{"name": "CIK0000019617-submissions-001.json"}]}
    }
    client = _client(handler)

    refs, diagnosis = dl.find_10ks(client, submissions, 19617, count=1)
    assert [r.fiscal_year for r in refs] == [2025]
    assert requested == []  # the recent block was enough

    refs, diagnosis = dl.find_10ks(client, submissions, 19617, count=2)
    assert [r.fiscal_year for r in refs] == [2025, 2024]
    assert requested == ["/submissions/CIK0000019617-submissions-001.json"]
    assert "found 2 of 2" in diagnosis
    assert "read 1 of 1 older history pages" in diagnosis


def test_download_logs_a_diagnosis_when_filings_are_missing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="download_edgar")
    dl.download(_client(FakeSec()), ["EXMP"], tmp_path, count=5)
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert errors == [
        "EXMP (CIK 1): found 3 of 5 10-K(s) among 6 filings (3 original 10-Ks; read 0 of 0 "
        "older history pages; 0 10-K rows skipped for lack of a period date)"
    ]


def test_pinned_cik_overrides_the_ticker_list(tmp_path: Path) -> None:
    sec = FakeSec()
    # EXMP maps to CIK 1 in the ticker list; pin CIK 1 explicitly for a ticker the list lacks.
    saved = dl.download(_client(sec), ["OLDX:1"], tmp_path, count=1)
    assert [p.name for p in saved] == ["OLDX_FY2024_10-K.htm"]
    meta = FilingMeta.model_validate_json((tmp_path / "OLDX_FY2024_10-K.meta.json").read_text())
    assert (meta.cik, meta.company) == (1, "Example Corp")
    assert "/submissions/CIK0000000001.json" in sec.paths
