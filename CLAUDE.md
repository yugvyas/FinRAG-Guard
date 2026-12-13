# FinRAG-Guard

RAG over SEC 10-K filings with cited answers, plus a hallucination checker that labels every claim
**supported / contradicted / unverifiable** with a 0–1 risk score. Full spec: `docs/PLAN.md` — read the
relevant section before starting a phase. Work one phase at a time; each phase has a gate in the plan.

## Architecture (short)

- **Indexing (once per corpus):** EDGAR 10-K HTML → `finrag/ingest/edgar.py` (strip iXBRL, tables as
  `a | b | c` pipe rows, split by Item) → `ingest/chunker.py` (~900-char prose chunks, 150-char overlap;
  tables never split mid-row, units caption attached) → hybrid index (BM25 + dense, `artifacts/index/`).
- **Query path:** `retrieval/` (ticker hard filter, fiscal-year soft boost ×1.25/×1.1, BM25 + dense top-40
  each, RRF `Σ 1/(60+rank)`, optional cross-encoder rerank → top 6) → `generation.py` (cite `[n]` after
  every sentence) → `hallucination/checker.py` → `pipeline.py`.
- **Checker:** claims → evidence alignment (BM25 top-3 sentences + cited chunk's best) → 4 signals:
  numeric verifier (domain core), NLI, citation check, optional LLM judge → aggregation.
  Input is `(answer, context chunks)` so it can audit any RAG system.
- **Surfaces:** `finrag/cli.py` (`finrag ingest|ask|check|eval`), `finrag/api/main.py` (FastAPI),
  `app/streamlit_app.py`.

## Conventions

- Python 3.11+, full type hints, `from __future__ import annotations` in every module.
- All shared data models are pydantic v2 models in `finrag/schemas.py`. Don't define ad-hoc dicts for
  things that cross module boundaries.
- Settings come only from `finrag/config.py` (`FINRAG_*` env vars / `.env`). Never read `os.environ`
  elsewhere.
- LLM and HTTP calls use plain `httpx`. No vendor SDKs (no `anthropic`, `openai`, `ollama` packages).
- **Every neural component must have an offline fallback** (LSA for embeddings, lexical NLI, extractive
  answerer, rerank skipped). Tests and CI run fully offline: no API keys, no model downloads.
- Neural deps live in the optional `[ml]` extra and are imported lazily inside functions, so the core
  package imports without them.
- Sentence splitting and tokenising go through `finrag/text.py` (finance-safe: no breaks on `$1.2`,
  `Inc.`, `U.S.`, `No.`).
- Never hard-code benchmark numbers into the README or docs; they must come from `eval/reports/`.
- When writing a numeric-parsing regex, add a comment explaining it and a unit test per format.

## Commands

```bash
make install   # create .venv (Python 3.11) and install the package with [dev] extras
make test      # pytest (offline)
make lint      # ruff check + ruff format --check
make format    # ruff format + ruff check --fix
make eval      # regenerate every reported metric (Phase 5; placeholder until then)
```

## Status

- [x] Phase 0: skeleton (pyproject, config, schemas, text, ruff, pytest, CI)
- [ ] Phase 1: data and ingestion
- [ ] Phase 2: retrieval
- [ ] Phase 3: generation
- [ ] Phase 4: hallucination checker
- [ ] Phase 5: benchmark and eval
- [ ] Phase 6: API, UI, Docker, CI eval smoke test
