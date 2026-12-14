"""The HTTP API on the sample filings, in process (no server, no network, no keys)."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")

from fastapi.testclient import TestClient

from finrag.api.main import JsonFormatter, Metrics, create_app
from finrag.config import Settings
from finrag.schemas import CheckResponse, HealthResponse, RAGAnswer

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample"
FUEL_Q = "What was Bluefin's fuel expense in 2024?"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    data = tmp_path / "data"
    shutil.copytree(SAMPLE, data / "sample")
    return Settings(
        data_dir=data,
        sample_dir=data / "sample",
        index_dir=tmp_path / "index",  # empty: the API falls back to the sample filings
        llm_provider="offline",
        log_json=False,
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as c:
        yield c


def test_health_on_the_sample_fallback(client: TestClient) -> None:
    health = HealthResponse.model_validate(client.get("/health").json())
    assert health.index_source == "sample"
    assert health.tickers == ["BLFN", "NWRB"] and health.filings == 2
    assert health.llm == "offline:extractive" and health.offline


def test_root_redirects_to_docs(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307 and response.headers["location"] == "/docs"


def test_query_answers_cites_and_checks(client: TestClient) -> None:
    response = client.post("/query", json={"question": FUEL_Q})
    assert response.status_code == 200
    result = RAGAnswer.model_validate(response.json())
    assert "$455 million" in result.answer and "[1]" in result.answer
    assert result.report is not None and result.report.claims
    assert not result.report.flagged
    assert set(result.timings_ms) == {"retrieve", "generate", "check"}


def test_query_options(client: TestClient) -> None:
    unchecked = client.post("/query", json={"question": FUEL_Q, "check": False}).json()
    assert unchecked["report"] is None and "check" not in unchecked["timings_ms"]
    filtered = client.post("/query", json={"question": FUEL_Q, "tickers": ["NWRB"], "k": 2}).json()
    assert {s["chunk"]["ticker"] for s in filtered["sources"]} == {"NWRB"}
    assert len(filtered["sources"]) == 2
    numeric = client.post("/query", json={"question": FUEL_Q, "signals": ["numeric"]}).json()
    assert all(c["nli_entail"] is None for c in numeric["report"]["claims"])


def test_query_errors(client: TestClient) -> None:
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={"question": "x", "signals": ["vibes"]}).status_code == 422
    # No key configured: the provider fails cleanly, as a bad gateway.
    no_key = client.post("/query", json={"question": FUEL_Q, "provider": "anthropic"})
    assert no_key.status_code == 502 and "API_KEY" in no_key.json()["detail"]
    no_model = client.post("/query", json={"question": FUEL_Q, "provider": "openai"})
    assert no_model.status_code == 400


def test_check_with_question_or_passages(client: TestClient) -> None:
    wrong = "Bluefin's fuel expense was $512 million in 2024 [1]."
    by_question = client.post("/check", json={"answer": wrong, "question": FUEL_Q})
    result = CheckResponse.model_validate(by_question.json())
    assert result.report.claims[0].verdict == "contradicted" and result.report.flagged
    assert result.sources and "retrieve" in result.timings_ms

    passages = ["Fuel expense decreased to $455 million in 2024 from $512 million in 2023."]
    right = "Fuel expense decreased to $455 million in 2024 [1]."
    by_context = CheckResponse.model_validate(
        client.post("/check", json={"answer": right, "context": passages}).json()
    )
    assert by_context.report.claims[0].verdict == "supported"
    assert by_context.sources[0].chunk.id == "context::0001"

    chunks = [s.chunk.model_dump(mode="json") for s in result.sources]
    as_chunks = client.post("/check", json={"answer": wrong, "context": chunks}).json()
    assert as_chunks["report"]["claims"][0]["verdict"] == "contradicted"

    assert client.post("/check", json={"answer": wrong}).status_code == 422


def test_ingest_uploads_and_folder(client: TestClient, settings: Settings) -> None:
    htm = SAMPLE / "BLFN_FY2024_10-K.htm"
    meta = SAMPLE / "BLFN_FY2024_10-K.meta.json"
    files = [
        ("files", (htm.name, htm.read_bytes(), "text/html")),
        ("files", (meta.name, meta.read_bytes(), "application/json")),
    ]
    response = client.post("/ingest", files=files)
    assert response.status_code == 200, response.text
    body = response.json()
    # Re-ingesting a filing replaces its chunks rather than duplicating them.
    assert body["filings"] == ["BLFN_FY2024_10-K"] and body["saved"]
    assert body["total_chunks"] == client.get("/health").json()["chunks"]
    assert (settings.index_dir / "meta.json").exists()
    assert client.get("/health").json()["index_source"] == str(settings.index_dir)

    folder = client.post("/ingest", data={"path": "sample"})
    assert folder.status_code == 200 and folder.json()["filings"] == [
        "BLFN_FY2024_10-K",
        "NWRB_FY2024_10-K",
    ]


def test_ingest_refuses_bad_input(client: TestClient) -> None:
    outside = client.post("/ingest", data={"path": "../../"})
    assert outside.status_code == 400 and "must be a folder under" in outside.json()["detail"]
    assert client.post("/ingest", data={"path": "nope"}).status_code == 400
    exe = client.post("/ingest", files=[("files", ("run.sh", b"echo", "text/plain"))])
    assert exe.status_code == 400
    # Directory parts of an uploaded name are dropped, so nothing escapes the upload folder;
    # a file with no sidecar and an unparseable name is rejected by the loader.
    sneaky = client.post("/ingest", files=[("files", ("../../x.htm", b"<p>hi</p>", "text/html"))])
    assert sneaky.status_code == 400
    assert client.post("/ingest").status_code == 422


def test_metrics_count_requests_and_stages(client: TestClient) -> None:
    client.get("/health")
    client.post("/query", json={"question": FUEL_Q})
    client.post("/query", json={"question": ""})
    m = client.get("/metrics").json()
    assert m["requests"]["POST /query"] == 2 and m["errors"]["POST /query"] == 1
    assert {"stage retrieve", "stage generate", "stage check"} <= set(m["latency"])
    assert m["latency"]["stage check"]["count"] == 1
    assert "GET /metrics" not in m["requests"]


def test_metrics_percentiles() -> None:
    metrics = Metrics()
    for ms in range(1, 101):
        metrics.record_stages({"check": float(ms)})
    snap = metrics.snapshot().latency["stage check"]
    assert snap.count == 100 and snap.p50_ms == pytest.approx(50.5) and snap.p95_ms > 94


def test_json_log_lines() -> None:
    import json
    import logging

    record = logging.LogRecord("finrag.api", logging.INFO, __file__, 1, "GET %s", ("/x",), None)
    record.status = 200
    line = json.loads(JsonFormatter().format(record))
    assert line["message"] == "GET /x" and line["status"] == 200 and line["level"] == "INFO"
