"""FastAPI service: ask questions over the index, audit any answer, add filings.

    GET  /health   index size, tickers and years, the configured LLM
    POST /query    question → cited answer + sources + CheckReport
    POST /check    answer + context (or a question to retrieve it) → CheckReport
    POST /ingest   uploaded filings, or a folder under FINRAG_DATA_DIR → re-built index
    GET  /metrics  requests, errors and latency (p50/p95) per endpoint and per stage

The index loads once at startup. With no index in FINRAG_INDEX_DIR, the two sample filings are
indexed in memory, so a fresh clone serves a working demo without data or keys. Every response
carries a per-stage timing breakdown; logs are one JSON object per line.
"""

from __future__ import annotations

import json
import logging
import tempfile
import threading
import time
from collections import Counter, defaultdict, deque
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import RedirectResponse
from starlette.concurrency import run_in_threadpool

from finrag import __version__
from finrag.config import Settings, get_settings
from finrag.hallucination.checker import Checker
from finrag.hallucination.evidence import chunks_from_json
from finrag.ingest.loader import FILING_SUFFIXES, load_corpus
from finrag.llm.providers import LLM, LLMError, make_llm
from finrag.pipeline import Pipeline
from finrag.retrieval.index import HybridIndex
from finrag.schemas import (
    CheckRequest,
    CheckResponse,
    Chunk,
    HealthResponse,
    IngestResponse,
    MetricsResponse,
    QueryRequest,
    RAGAnswer,
    RetrievedChunk,
    StageLatency,
)

log = logging.getLogger("finrag.api")

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # one 10-K is 1-15 MB of HTML
_LOG_FIELDS = ("method", "path", "status", "duration_ms", "client")


# --------------------------------------------------------------------------------------------
# Logging and metrics
# --------------------------------------------------------------------------------------------


class JsonFormatter(logging.Formatter):
    """One JSON object per line: time, level, logger, message and any request fields."""

    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        out.update({k: getattr(record, k) for k in _LOG_FIELDS if hasattr(record, k)})
        if record.exc_info:
            out["exception"] = self.formatException(record.exc_info)
        return json.dumps(out)


def configure_logging(settings: Settings) -> None:
    """Send the package's logs to stderr, as JSON lines unless FINRAG_LOG_JSON=false."""
    logger = logging.getLogger("finrag")
    if any(getattr(h, "_finrag", False) for h in logger.handlers):
        return
    handler = logging.StreamHandler()
    handler._finrag = True  # type: ignore[attr-defined]
    if settings.log_json:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


class Metrics:
    """Request counts and recent latencies (the last 1,000 per key), safe across threads."""

    def __init__(self, window: int = 1000) -> None:
        self.started = time.monotonic()
        self.requests: Counter[str] = Counter()
        self.errors: Counter[str] = Counter()
        self.latency: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self._lock = threading.Lock()

    def record_request(self, endpoint: str, status: int, ms: float) -> None:
        with self._lock:
            self.requests[endpoint] += 1
            if status >= 400:
                self.errors[endpoint] += 1
            self.latency[f"request {endpoint}"].append(ms)

    def record_stages(self, timings: dict[str, float]) -> None:
        with self._lock:
            for stage, ms in timings.items():
                self.latency[f"stage {stage}"].append(ms)

    def snapshot(self) -> MetricsResponse:
        with self._lock:
            latency = {
                key: StageLatency(
                    count=len(v),
                    p50_ms=round(float(np.percentile(v, 50)), 1),
                    p95_ms=round(float(np.percentile(v, 95)), 1),
                )
                for key, v in sorted(self.latency.items())
                if v
            }
            return MetricsResponse(
                requests=dict(self.requests),
                errors=dict(self.errors),
                latency=latency,
                uptime_s=round(time.monotonic() - self.started, 1),
            )


# --------------------------------------------------------------------------------------------
# Service state
# --------------------------------------------------------------------------------------------


class Service:
    """The loaded index plus cached LLM clients and checkers, shared by every request."""

    def __init__(self, settings: Settings, index: HybridIndex, index_source: str) -> None:
        self.settings = settings
        self.index = index
        self.index_source = index_source
        self.metrics = Metrics()
        self._llms: dict[tuple[str, str | None], LLM] = {}
        self._checkers: dict[tuple[str, str | None, tuple[str, ...] | None], Checker] = {}
        self._lock = threading.Lock()  # guards the caches and index swaps
        self._ingest_lock = threading.Lock()

    @classmethod
    def start(cls, settings: Settings) -> Service:
        try:
            index = HybridIndex.load(settings.index_dir, settings)
            source = str(settings.index_dir)
        except FileNotFoundError:
            log.warning(
                "No index in %s; indexing the sample filings in %s (in memory)",
                settings.index_dir,
                settings.sample_dir,
            )
            index = HybridIndex.build(load_corpus(settings.sample_dir, settings).chunks, settings)
            source = "sample"
        log.info("Index ready: %d chunks from %s", len(index), source)
        return cls(settings, index, source)

    def settings_for(self, provider: str | None, model: str | None) -> Settings:
        if provider is None and model is None:
            return self.settings
        update: dict[str, Any] = {"llm_model": model}
        if provider is not None:
            update["llm_provider"] = provider
        elif model is not None:
            update["llm_provider"] = self.settings.llm_provider
        return self.settings.model_copy(update=update)

    def llm(self, settings: Settings) -> LLM:
        key = (settings.llm_provider, settings.llm_model)
        with self._lock:
            if key not in self._llms:
                self._llms[key] = make_llm(settings)
            return self._llms[key]

    def checker(self, settings: Settings, llm: LLM, signals: Sequence[str] | None) -> Checker:
        sig = tuple(sorted(signals)) if signals is not None else None
        key = (settings.llm_provider, settings.llm_model, sig)
        with self._lock:
            if key not in self._checkers:
                base = Checker.from_settings(settings, llm)
                if sig is not None:
                    base = Checker(settings, nli=base.nli, judge=base.judge,
                                   decomposer=base.decomposer, signals=sig)  # fmt: skip
                self._checkers[key] = base
            return self._checkers[key]

    def ingest(self, folder: Path) -> IngestResponse:
        """Parse the filings in ``folder``, replace any with the same doc id, rebuild the index
        and save it. One ingest at a time; queries keep using the old index until the swap."""
        s = self.settings
        with self._ingest_lock:
            start = time.perf_counter()
            try:
                corpus = load_corpus(folder, s)
            except (FileNotFoundError, ValueError) as exc:
                raise HTTPException(400, str(exc)) from exc
            parsed = time.perf_counter()
            new_docs = {c.doc_id for c in corpus.chunks}
            kept = [c for c in self.index.chunks if c.doc_id not in new_docs]
            index = HybridIndex.build([*kept, *corpus.chunks], s)
            built = time.perf_counter()
            saved = True
            try:
                index.save(s.index_dir)
            except OSError as exc:
                saved = False
                log.warning("Index not saved to %s: %s (kept in memory)", s.index_dir, exc)
            with self._lock:
                self.index = index
                self.index_source = str(s.index_dir) if saved else "memory"
        timings = {
            "parse": round(1000 * (parsed - start), 1),
            "index": round(1000 * (built - parsed), 1),
        }
        self.metrics.record_stages(timings)
        return IngestResponse(
            filings=sorted(new_docs),
            chunks_added=len(corpus.chunks),
            total_chunks=len(index),
            saved=saved,
            timings_ms=timings,
        )


def _service(request: Request) -> Service:
    service: Service = request.app.state.service
    return service


# --------------------------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------------------------


def create_app(settings: Settings | None = None) -> FastAPI:
    """The app; ``settings`` overrides the environment (tests pass their own)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        s = settings or get_settings()
        configure_logging(s)
        app.state.service = Service.start(s)
        yield

    app = FastAPI(
        title="FinRAG-Guard",
        version=__version__,
        summary="Cited answers over SEC 10-K filings, with every claim checked against them.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def record(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            ms = round(1000 * (time.perf_counter() - start), 1)
            endpoint = f"{request.method} {request.url.path}"
            service = getattr(request.app.state, "service", None)
            if service is not None and request.url.path != "/metrics":
                service.metrics.record_request(endpoint, status, ms)
            log.info(
                "%s %s %d",
                request.method,
                request.url.path,
                status,
                extra={"method": request.method, "path": request.url.path, "status": status,
                       "duration_ms": ms},
            )  # fmt: skip

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        service = _service(request)
        chunks = service.index.chunks
        s = service.settings
        return HealthResponse(
            chunks=len(chunks),
            filings=len({c.doc_id for c in chunks}),
            tickers=sorted({c.ticker for c in chunks}),
            fiscal_years=sorted({c.fiscal_year for c in chunks}),
            index_source=service.index_source,
            llm=_llm_label(s),
            offline=s.is_offline,
        )

    @app.post("/query", response_model=RAGAnswer)
    def query(body: QueryRequest, request: Request) -> RAGAnswer:
        service = _service(request)
        try:
            s = service.settings_for(body.provider, body.model)
            llm = service.llm(s)
            checker = service.checker(s, llm, body.signals)
            pipeline = Pipeline(service.index, llm, s, checker)
            result = pipeline.ask(
                body.question,
                body.k,
                tickers=body.tickers,
                fiscal_years=body.fiscal_years,
                check=body.check,
            )
        except ValueError as exc:  # a provider that needs FINRAG_LLM_MODEL, unknown signals
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMError as exc:  # missing key, provider down, refusal
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        service.metrics.record_stages(result.timings_ms)
        return result

    @app.post("/check", response_model=CheckResponse)
    def check(body: CheckRequest, request: Request) -> CheckResponse:
        service = _service(request)
        timings: dict[str, float] = {}
        start = time.perf_counter()
        if body.context is not None:
            context: list[Any] = list(body.context)
            is_chunks = bool(context) and isinstance(context[0], Chunk)
            chunks = context if is_chunks else chunks_from_json(context)
            sources = [RetrievedChunk(chunk=c, score=0.0) for c in chunks]
        elif body.question:
            sources = service.index.search(body.question, body.k, tickers=body.tickers)
            timings["retrieve"] = round(1000 * (time.perf_counter() - start), 1)
        else:
            raise HTTPException(422, "Give the answer's context, or a question to retrieve it")
        if not sources:
            raise HTTPException(422, "The context is empty")
        checked = time.perf_counter()
        try:
            checker = service.checker(service.settings, service.llm(service.settings), body.signals)
            report = checker.check(body.answer, sources)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMError as exc:  # the judge or decomposition failed outright
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        timings["check"] = round(1000 * (time.perf_counter() - checked), 1)
        service.metrics.record_stages(timings)
        return CheckResponse(report=report, sources=sources, timings_ms=timings)

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(
        request: Request,
        files: Annotated[list[UploadFile] | None, File(description="10-K .htm/.pdf/.txt, "
                                                       "with optional .meta.json sidecars")] = None,
        path: Annotated[str | None, Form(description="A folder under FINRAG_DATA_DIR")] = None,
    ) -> IngestResponse:  # fmt: skip
        service = _service(request)
        with tempfile.TemporaryDirectory(prefix="finrag-upload-") as tmp:
            if files:
                folder = Path(tmp)
                for upload in files:
                    name = Path(upload.filename or "").name  # no directories from the client
                    if not name.endswith((*FILING_SUFFIXES, ".meta.json")):
                        raise HTTPException(400, f"{name or 'file'}: not a filing or sidecar")
                    data = await upload.read(MAX_UPLOAD_BYTES + 1)
                    if len(data) > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, f"{name}: larger than 50 MB")
                    (folder / name).write_bytes(data)
            elif path:
                folder = _inside_data_dir(path, service.settings)
            else:
                raise HTTPException(422, "Upload files, or give a folder path")
            # Parsing and indexing take seconds: off the event loop.
            return await run_in_threadpool(service.ingest, folder)

    @app.get("/metrics", response_model=MetricsResponse)
    def metrics(request: Request) -> MetricsResponse:
        return _service(request).metrics.snapshot()

    return app


def _llm_label(settings: Settings) -> str:
    try:
        return f"{settings.llm_provider}:{settings.llm_model_name}"
    except ValueError:
        return f"{settings.llm_provider}:(set FINRAG_LLM_MODEL)"


def _inside_data_dir(path: str, settings: Settings) -> Path:
    """Resolve ``path`` (relative to FINRAG_DATA_DIR, or absolute) and refuse anything outside
    that directory, so the endpoint can't be used to read the rest of the server's disk."""
    root = settings.data_dir.resolve()
    target = (root / path).resolve()
    if not target.is_relative_to(root):
        raise HTTPException(400, f"{path}: must be a folder under {settings.data_dir}")
    if not target.is_dir():
        raise HTTPException(400, f"{path}: no such folder under {settings.data_dir}")
    return target


app = create_app()
