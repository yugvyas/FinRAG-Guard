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
- **Surfaces:** `finrag/cli.py` (`finrag ingest|index|search|ask|check|serve`),
  `finrag/api/main.py` (FastAPI), `app/streamlit_app.py` (talks only to the API).
  Design doc: `docs/ARCHITECTURE.md`.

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
make install   # create .venv (Python 3.11) and install the package with [dev,api,ui] extras
make test      # pytest (offline)
make lint      # ruff check + ruff format --check
make format    # ruff format + ruff check --fix
make eval      # retrieval ablation, benchmark build, checker eval → eval/reports/ + README (real index)
make smoke     # CI eval smoke test on data/sample (F1 and numeric-recall floors)
make serve     # API on :8000 (/docs);  make ui → Streamlit on :8501;  make docker → compose up

finrag -v ingest data/sample          # parse + chunk a folder; prints per-Item chunk counts
finrag ingest data/raw --strict       # exit 1 if any filing lacks Item 7 or Item 8
finrag index                          # build artifacts/index/ from chunks.jsonl (BM25 + LSA, ~3 s)
finrag search "question" [--mode bm25|dense|hybrid] [--rerank]   # prints routing + top chunks
python eval/retrieval_eval.py         # retrieval ablation; --update-readme rewrites the README table
finrag ask "question" [--provider offline|anthropic|openai|ollama] [--json] [--no-check]
finrag check "answer [1]." [--question Q | --context ctx.json | --from-json ask.json] [--fail-on-flag]
python eval/build_benchmark.py        # → eval/benchmark.jsonl (seeded; same index → same file)
python eval/run_eval.py [--update-readme] [--backends offline,ollama] [--judge]   # checker report
python eval/collect_real_claims.py --provider ollama   # unlabelled real claims to hand-label
python eval/label_real_claims.py      # label them in the terminal → eval/real_world.jsonl (resumable)
SEC_USER_AGENT="Name email" python scripts/download_edgar.py -v   # 10 tickers × 2 years → data/raw
```

## Ingestion notes

- `data/sample/` holds 2 fictional filings (NWRB, BLFN) with deliberate EDGAR quirks; tests depend on
  their exact numbers, so change them only together with the tests.
- `tests/fixtures/edgar_fixture.html` covers parser edge cases (TOC, hidden iXBRL header, running
  headers, cross-references, combined "Items 1 and 2").
- Downloaded filings go to `data/raw/` (git-ignored); chunks go to `artifacts/index/chunks.jsonl`.
- Real-filing quirks handled in `ingest/edgar.py` (each has a regression test):
  - JPM/NVDA make Items 7/8 short pointers and attach the real MD&A / statements after Item 15;
    exact headings there ("Management's discussion and analysis", "Report of Independent
    Registered Public Accounting Firm", "Exhibit Index") re-start Items 7, 8 and 15.
  - iXBRL splits numbers across inline tags, so table cells join inline pieces with no separator.
  - Page furniture (page numbers, "Table of Contents", lone bullets, running headers/footers
    repeated 20+ times per filing) is dropped before sectioning; Item and anchor headings stay.
- `download_edgar.py` takes `TICKER:CIK` pins (XOM's ticker now maps to a new registrant with no
  10-K; its filings are under CIK 34088) and reads older submissions pages when the `recent` block lacks enough 10-Ks
  (JPM files thousands of 424B2s a year) and logs a diagnosis per ticker.

## Retrieval notes

- BM25 (`retrieval/bm25.py`) is hand-written on a hashed sparse matrix (unigrams + bigrams, no
  vocabulary to store). BM25 and LSA both tokenise with `tokenize(..., stem_words=True)`: the
  suffix stemmer in `text.py` maps employ/employed/employees together. Changing the tokenizer
  changes the index: rebuild with `finrag index` and re-run `make eval`.
- Index files are pickles (`bm25.pkl`, `lsa.pkl`): only load indexes you built.
  `meta.json` carries an `INDEX_VERSION`; bump it when the on-disk format changes.
- The router (`retrieval/router.py`) derives company aliases from SEC names ("COCA COLA CO" →
  "coca cola", "coca"); tickers only match when written in capitals. Extra aliases go in
  `EXTRA_ALIASES`.
- `eval/questions.jsonl`: each question lists every phrase in the filings that states its answer.
  Find alternatives by searching the whole corpus for the answer value, never from one system's
  results. Don't tune retrieval against individual misses: 50 questions overfit easily.

## Generation notes

- `generation.py` owns the prompt layout (`build_prompt` / `parse_prompt`): each source is
  `[n] TICKER | FY2024 | Item 7 MD&A[ | table]`, then `Company:` and optional `Caption:` lines.
  The offline `ExtractiveLLM` parses that same text, so change both together (tests cover it).
- `llm/providers.py`: Anthropic goes to `POST /v1/messages` with `anthropic-version: 2026-10-21`,
  no `temperature` (current Claude models reject sampling parameters), `output_config.effort`,
  and server-side refusal fallbacks (`fallbacks: "default"` + its beta header). Thinking is
  always on and counts against `max_tokens`, hence `FINRAG_ANTHROPIC_MAX_TOKENS` (16k) separate
  from `FINRAG_LLM_MAX_TOKENS` (700, openai/ollama). Retries: 429 / 5xx / network errors only.
- The extractive answerer copies sentences or table rows verbatim and abstains below 50%
  coverage of the question's topic words; its misses are abstentions or off-target sentences,
  never invented facts. Don't tune it against eval questions.

## Checker notes

- `hallucination/numeric.py` is the core. Every number regex there has a comment and a test in
  `tests/test_numeric.py`. Years, dates, Item/Note/Tier numbers and `(1)` footnotes are not
  values; `(1,234)` and `(5.2)%` are negatives. Table rows are checked as rendered sentences
  ("Fuel: 455 (2024); 512 (2023)", from `chunker.table_sentences`) with the caption's scale,
  except per-share rows. A number after "from" / "compared with" is the prior year's.
- Tolerance: a claim figure within its printed rounding matches; the 2% relative tolerance
  (`numeric_rel_tol`) applies only to rounded figures. 4+ significant digits (`_EXACT_DIGITS`,
  "97,690") is an exact copy, so 97,690 is not 2023's 96,773 though they're within 2%.
- Match vs mismatch needs context: the claim number's nearby content words (company names
  removed) must overlap the evidence number's. No overlap → `absent`, never `mismatch`.
- Exception for real answers' wording ("buybacks" vs "repurchased"): an exact copy of a figure
  with 3+ significant digits, in its own period, sharing at least one context word, with no
  rival, is a match. An entity swap shares no words with the row it copied, so stays absent.
- A year after "compared to" / "from" / "versus" is the comparison year: it never dates the
  sentence's other figures. Lexical NLI checks stop words after stemming too ("were" → "wer"),
  drops scale words, and accepts a company name written as one word ("JPMorganChase").
- Lexical NLI squares coverage and damps contradictions from 1-2 word claims; evidence that
  states the claim outright (entail >= 0.95) overrides clashes with other sentences.
- Deliberate addition to the plan's rules: **supported** also needs `citation_ok` not False
  (right fact, wrong source → unverifiable). Risk weights are hand-set in `RiskWeights`; Phase 5
  refits them from `features(ClaimResult)`. `Checker(signals=...)` switches signals off for
  ablations.
- A cited chunk supports a claim with numbers only through those numbers (word overlap alone
  doesn't count), so a citation to a sibling table row with other figures is caught.
- Known limit: a pronoun subject ("It was $610 million") leaves its number `absent`;
  `FINRAG_CLAIM_DECOMPOSITION` has the LLM repeat the subject.

## Eval notes

- `eval/benchmark.jsonl` (committed) is generated from the real index by
  `eval/build_benchmark.py`: 50 numeric sentences/rows per company, stratified by Item, each
  giving the original, a paraphrase when a template fits, and 2 corruptions of the least-used
  applicable types. Companies split 30/70 dev/test (`DEV_SHARE`); dev only fits the risk
  calibration. Labels are by construction: check the generator, not individual items.
- Fix checker bugs from **dev** misses only; test numbers are reported, never tuned against.
- `eval/run_eval.py` writes `eval/reports/checker_<date>.{json,md}` plus two SVG charts
  (`eval/charts.py`, hand-written, validated palette, dark-mode aware). The weak-spot list in
  the report and README is generated from thresholds (`WEAK_RECALL`, `WEAK_FALSE_FLAGS`);
  the reason text per claim type is in `WHY`, so keep it true when the checker changes.
- With `[ml]` installed, `make eval` adds DeBERTa rows (benchmark and real-world) and the
  re-rank row; tests pass `evaluate(..., deberta=False)` so they never load a model.
- Real-world set: `collect_real_claims.py` appends to `eval/real_world_unlabelled.jsonl`
  (git-ignored); `label_real_claims.py` shows each claim with its cited sources (never the
  checker's verdict) and appends labels to `eval/real_world.jsonl`, reported when present.
  Labels carry `split`: the first 51 are `dev` (the checker was fixed on misses in them);
  the labeller writes `test` by default, and the report uses test labels once any exist.
  Local models (pass `--model`; the config default `llama3.1:8b` isn't pulled): `qwen3:8b`
  reasons before answering, so run it with `FINRAG_LLM_MAX_TOKENS=4000`; it made no
  hallucinations in 118 claims. `llama3.2:3b` is fast and sloppier, the source of the real
  hallucinations. The report gives the catch count and a per-model table, not a bare F1.

## Service notes

- The API (`finrag/api/main.py`) loads the index once in the lifespan handler; with none in
  `FINRAG_INDEX_DIR` it indexes `data/sample` in memory (`index_source: "sample"`). Tests use
  `create_app(Settings(...))`, never the module-level `app`.
- LLM clients and checkers are cached per (provider, model, signals). Missing keys surface as
  502, bad config (no `FINRAG_LLM_MODEL` for openai, unknown signals) as 400/422.
- `/ingest` only reads folders under `FINRAG_DATA_DIR` and strips directories from uploaded
  names; it rebuilds the whole index (seconds) off the event loop, one ingest at a time.
- Request/response models live in `finrag/schemas.py`. The UI's HTML comes from
  `finrag/render.py` (pure, tested); verdicts carry a mark as well as a colour.
- UI look ("The Filing Form", see DESIGN.md): theme in `.streamlit/config.toml` (copied into the
  image), stylesheet in `finrag/app.css`. `st.html` strips inline `<svg>` and drops a `<style>`
  containing `<`, so marks are CSS masks with URL-encoded data URIs. Streamlit caches imported
  modules: restart the UI after editing `render.py` or `app.css`.
- `finrag/hallucination/perturb.py` holds the text corruptions shared by the benchmark and the
  UI's "Inject a hallucination" button. Changing them changes `eval/benchmark.jsonl`: rebuild it
  and check the diff.
- README and `docs/ARCHITECTURE.md` results sit between `<!-- headline:* -->`, `<!-- findings:* -->`
  (README only),
  `<!-- checker-eval:* -->` and `<!-- retrieval-ablation:* -->` markers, rewritten by `make eval`.
- Docker: one image for both services (`EXTRAS=api,ui` light, `api,ui,ml` full with models baked
  in); compose mounts `./artifacts`. The image is built and smoke-tested in CI.

## Status

- [x] Phase 0: skeleton (pyproject, config, schemas, text, ruff, pytest, CI)
- [x] Phase 1: data and ingestion (20 real 10-Ks → 13,247 chunks, Items 7 and 8 in all 20)
- [x] Phase 2: retrieval (gate met with LSA; re-rank row run with `[ml]`; BGE not run yet)
- [x] Phase 3: generation (all 4 providers behind `LLM.complete`; offline and Ollama run for
  real; Anthropic and OpenAI untested live)
- [x] Phase 4: hallucination checker (95 tests; DeBERTa NLI run in the eval; judge untested live)
- [x] Phase 5: benchmark and eval (synthetic benchmark + report; 293 hand-labelled real
  claims from qwen3:8b and llama3.2:3b; LLM judge and non-offline end-to-end backends
  not run)
- [x] Phase 6: API, UI, Docker, CI eval smoke test (image built and smoke-tested in CI)
- [x] Finish: UI redesign, README screenshots and generated findings (430+ tests)
