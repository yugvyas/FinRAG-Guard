# FinRAG-Guard: Domain-specific RAG & hallucination checker for SEC filings

Dec 13, 2026 · Arish Singh

> Source of truth for the build. Converted from `FinRAG-Guard project plan.pdf`.

## Overview

FinRAG-Guard answers questions about SEC 10-K filings with cited sources. It then checks every claim in its own answer and labels each one supported, contradicted or unverifiable, with a risk score and the evidence sentence behind it.

Finance is a strong domain for this project. Answers are mostly numbers, numbers are where LLMs hallucinate most, and a wrong figure in an earnings answer has a clear cost. That gives the checker something concrete and measurable to catch.

### Goals

- Grounded Q&A over real 10-Ks: ask "How did Apple's services revenue change in FY2024?" and get a cited answer.
- A hallucination checker that works on any answer plus its context, not just this system's own output.
- A labelled benchmark with reported precision, recall, F1 and AUROC, plus ablations for each checker signal.
- Production-style packaging: FastAPI service, Streamlit demo, Docker, tests and CI.

### What makes it stand out (vs. a typical RAG tutorial)

1. **Domain-aware numeric verification.** It parses "$1.2 billion", "1,187.4 million", "12.3%" and "150 bps" into normalised quantities and checks them against the evidence, respecting rounding precision.
2. **Multi-signal detection.** Numeric checks, NLI entailment, citation checks and an optional LLM judge are combined, and an ablation shows what each signal adds.
3. **Measured, not claimed.** A synthetic-perturbation benchmark built from real filings reports per-error-type recall, covering number, scale, period, entity and direction errors.
4. **Filing-aware retrieval.** It chunks by 10-K Item, keeps tables intact with their units, routes queries by ticker and fiscal year, and uses hybrid BM25 + dense search with RRF.
5. **Runs fully offline.** It falls back to LSA embeddings, lexical NLI and an extractive answerer, so tests and CI need no API keys or model downloads.

## Architecture

The system has two paths that share one index. Indexing runs once per corpus. The query path retrieves, generates a cited answer, and passes every claim through the checker before the user sees it.

```mermaid
flowchart LR
  subgraph Indexing["Indexing, once per corpus"]
    A[EDGAR 10-Ks<br/>about 20 filings] --> B[Parse + Item split<br/>tables as pipe rows]
    B --> C[Chunker<br/>tables kept whole]
    C --> D[Hybrid index<br/>BM25 + dense vectors]
  end
  subgraph Query["Query time"]
    E[Query router<br/>ticker + fiscal year] --> F[Hybrid retrieve<br/>RRF, optional rerank]
    F --> G[LLM answer<br/>cites n per sentence]
    G --> V[Verified answer<br/>API + Streamlit UI]
  end
  D --> F
  subgraph Checker["Hallucination checker"]
    H[Claim split<br/>citations kept] --> I[Evidence align<br/>top-3 sentences]
    I --> N1[Numeric verifier]
    I --> N2[NLI entailment]
    I --> N3[Citation check]
    I --> N4[LLM judge optional]
    N1 & N2 & N3 & N4 --> J[Aggregate<br/>verdict + risk 0 to 1<br/>faithfulness score]
  end
  G -- answer + sources --> H
  J -- claim report --> V
```

The numeric verifier is the domain-specific core. The other three signals are general-purpose, and the ablation in the evaluation shows what each one adds.

## Tech stack and repo layout

The stack is Python 3.11+ with light core dependencies. Neural models are an optional `[ml]` extra, so the core runs on a laptop CPU.

| Layer | Choice | Offline fallback |
|---|---|---|
| Parsing | BeautifulSoup (EDGAR HTML/iXBRL), pypdf | none |
| Sparse retrieval | BM25 (own implementation on a scikit-learn sparse matrix) | none |
| Dense retrieval | sentence-transformers `BAAI/bge-small-en-v1.5`; FAISS optional | LSA (TF-IDF + TruncatedSVD) |
| Re-ranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` (optional) | skipped |
| NLI | `cross-encoder/nli-deberta-v3-small` (or `-base`) | lexical overlap + negation scorer |
| LLM | Anthropic, OpenAI-compatible, or Ollama via plain httpx | extractive answerer |
| Service | FastAPI + uvicorn | none |
| UI | Streamlit | none |
| Quality | pytest, ruff, GitHub Actions | none |
| Packaging | pyproject extras `[ml,api,ui,dev]`, Docker, docker-compose | none |

```
finrag-guard/
├── finrag/
│   ├── config.py          # Settings from FINRAG_* env vars / .env
│   ├── schemas.py         # Chunk, RetrievedChunk, ClaimResult, CheckReport, RAGAnswer
│   ├── text.py            # finance-safe sentence splitter, tokeniser
│   ├── ingest/            # edgar.py (HTML→text, Item split), chunker.py, loader.py
│   ├── retrieval/         # bm25.py, embeddings.py, index.py (hybrid+RRF), rerank.py
│   ├── llm/               # providers.py (Anthropic/OpenAI/Ollama/Extractive)
│   ├── generation.py      # prompt building, cited answers
│   ├── hallucination/     # claims.py, numeric.py, nli.py, judge.py, checker.py
│   ├── pipeline.py        # retrieve → generate → check
│   ├── api/main.py        # FastAPI
│   └── cli.py             # finrag ingest | ask | check | eval
├── app/streamlit_app.py
├── eval/                  # build_benchmark.py, run_eval.py, questions.jsonl, reports/
├── scripts/download_edgar.py
├── data/sample/           # small corpus for tests and the demo
├── tests/
├── docs/ARCHITECTURE.md
├── Dockerfile, docker-compose.yml, Makefile, .env.example
└── pyproject.toml, README.md
```

## Data, ingestion and chunking

The corpus is about 10 companies × 2 fiscal years of 10-Ks pulled from SEC EDGAR, roughly 20 filings and 8–12k chunks. That is big enough to be realistic and small enough to index on a CPU in minutes.

### Corpus

- Pick a mix: AAPL, MSFT, NVDA, AMZN, JPM, XOM, JNJ, TSLA, WMT, KO. These cover tech, banks, energy, pharma and retail, so the vocabulary varies.
- `scripts/download_edgar.py` gets each ticker's CIK from `company_tickers.json`, lists filings from `data.sec.gov/submissions/CIK##########.json`, and downloads the primary 10-K document. SEC requires a `User-Agent` header with your name and email, and limits clients to 10 requests per second.
- Save files as `TICKER_FY2024_10-K.htm` with a `.meta.json` sidecar holding company, ticker, fiscal year, filing date and accession number.
- Also ship a tiny `data/sample/` corpus (2 short, clearly fictional filings) so tests and the demo run without downloads.
- Optional: pull XBRL `companyfacts` JSON for the same companies. It gives ground-truth numbers (Revenues, NetIncomeLoss, EPS) for the benchmark.

### Parsing (`ingest/edgar.py`)

- Remove `<script>`, `<style>` and the hidden `ix:header` iXBRL block.
- Render every `<table>` as pipe-separated rows (`Revenue | 391,035 | 383,285`) so numbers keep their row and column labels. Drop stray `$`, `)` and `%` cells.
- Normalise whitespace, NBSPs and curly quotes.
- Split by Item headings (`Item 1`, `1A`, `7`, `7A`, `8`, ...) with a regex. Skip table-of-contents hits by dropping sections under 200 characters, and keep the longest occurrence of each Item.

### Chunking (`ingest/chunker.py`)

- Prose: sentence-packed chunks of about 900 characters with a 150-character sentence overlap. Use a finance-safe sentence splitter that does not break on `$1.2`, `Inc.` or `U.S.`.
- Tables: never split mid-row. Long tables are split by rows with the header repeated. The short paragraph just above a table (for example "in millions, except per-share data") is attached as its caption, because it carries the units.
- Metadata on every chunk: `doc_id, company, ticker, fiscal_year, form, section, section_title, is_table`.
- When indexing, prepend a contextual header (`Apple AAPL fiscal year 2024 Item 7 MD&A`) to each chunk. It helps a lot with queries like "FY2024 revenue".

**Done when:** every Item 7 and Item 8 in the corpus parses into sections, no chunk splits a table row, and a unit test parses a small EDGAR-style HTML fixture into the expected Items.

## Retrieval

Retrieval is hybrid: BM25 and dense vectors each return their top 40 candidates, and Reciprocal Rank Fusion merges them. Metadata routing and an optional cross-encoder then refine the top 6. Exact matches matter in finance (tickers, line-item names like "diluted EPS"), which is why BM25 stays in the mix alongside semantic search.

1. **Query parsing.** Detect tickers and company names known to the index, and fiscal years (`2024`, `FY24`, `fiscal 2023`).
2. **Ticker filter (hard).** If a ticker is detected, search only that company's chunks. If nothing survives the filter, fall back to the full corpus.
3. **Year boost (soft).** Multiply by 1.25 for chunks from that fiscal year's filing and by 1.1 for chunks that mention the year. Do not hard-filter, because a FY2024 10-K also reports FY2023 comparatives.
4. **Hybrid search.** BM25 over unigrams and bigrams, plus cosine similarity on normalised embeddings. BGE needs its query instruction prefix.
5. **RRF.** `score = Σ 1/(60 + rank)` across both lists.
6. **Re-rank (optional).** A cross-encoder over the top 18 keeps the top 6.
7. **Persistence.** Save `chunks.jsonl`, `vectors.npy`, `bm25.pkl` and `meta.json` under `artifacts/index/`. Use FAISS only if the corpus grows past about 100k chunks.

**Retrieval eval set:** write 40–60 questions by hand, each with a gold evidence string (an exact phrase from the filing). A retrieved chunk counts as a hit if it contains the gold string, so the eval survives changes to chunking.

**Metrics:** Recall@1/3/6, MRR and nDCG@6. Compare BM25-only, dense-only, hybrid and hybrid + re-rank.

**Done when:** hybrid beats both single retrievers on Recall@6, and the ablation table is in the README.

## Generation

The generator gets the top 6 chunks as numbered sources and must cite `[n]` after every sentence. When the sources don't hold the answer, it must say so instead of guessing. Every backend sits behind one `LLM.complete(system, prompt)` interface, chosen with `FINRAG_LLM_PROVIDER`.

### Providers (`llm/providers.py`, plain httpx, no SDKs)

- `anthropic`: Messages API; the model comes from `FINRAG_LLM_MODEL`.
- `openai`: any OpenAI-compatible endpoint (OpenAI, Groq, Together, vLLM, LM Studio) via `FINRAG_OPENAI_BASE_URL`.
- `ollama`: local models (for example `llama3.1:8b` or `qwen2.5:7b`). Free, and handy for showing the checker catching a weaker model's hallucinations.
- `offline`: an extractive answerer that picks the source sentences that best overlap the question and cites them. It is deterministic, needs no keys, and doubles as a "can't hallucinate" baseline.

### Prompt rules (system prompt)

- Use only the numbered sources. Cite `[n]` after each sentence.
- Copy numbers exactly as written, with their units and period. Never compute a figure that isn't stated, unless you show the inputs and cite both sources.
- Name the fiscal year for every figure.
- If the sources are insufficient, reply "The filings provided do not contain this."
- Each source block header carries `ticker | FY | Item` so the model can tell periods apart.

**Settings:** temperature 0, max 700 tokens, and retries with backoff on 429 and 5xx responses.

**Done when:** the same question runs through all 4 providers by changing one environment variable, and the offline provider passes the test suite.

## Hallucination checker

The checker splits an answer into atomic claims. For each claim it finds the best evidence sentences, runs four independent signals, and combines them into a verdict and a risk score from 0 to 1. Its input is `(answer, context chunks)`, so it can also audit answers from other systems.

### 1. Claim extraction (`claims.py`)

- Default: the finance-safe sentence splitter, with `[n]` citations stripped out and kept as `cited_sources`.
- Optional: an LLM decomposes compound sentences into atomic facts ("Revenue rose 8% to $4.8B" becomes 2 claims).
- Skip non-factual sentences such as hedges and "the filings do not contain...".

### 2. Evidence alignment

- Split every retrieved chunk into sentences. Table rows count as sentences.
- Rank them by BM25 against the claim and keep the top 3 as evidence, plus the cited chunk's best sentence.

### 3. Signal A: numeric verifier (`numeric.py`), the domain-specific core

- Extract quantities with type, value and unit: currency with a scale (thousand, million, billion, `$M`, `$B`, and "in millions" table captions), percentages, basis points, per-share amounts, and counts. Treat years and Item numbers as context, not values.
- Normalise to a base unit, so $1.2 billion = 1,200 million = 1.2e9.
- Tolerance comes from the claim's stated precision: "$1.2 billion" matches anything from 1.15 to 1.25 billion, plus a configurable 2% relative tolerance.
- Status per number: `match` (found in evidence), `mismatch` (evidence has the same kind of quantity in the same context but a different value), or `absent`.
- Direction check: "increased" in the claim versus "decreased" or a negative change in the evidence counts as a contradiction.
- Period check: the fiscal year in the claim must match the year of the evidence column or sentence.

### 4. Signal B: NLI (`nli.py`)

- A DeBERTa-v3 NLI cross-encoder scores (evidence, claim) and gives P(entail) and P(contradict). Take the max over evidence sentences, and over the concatenated top 2 for claims that need more than one sentence.
- Offline fallback: content-token coverage plus negation mismatch plus entity overlap.

### 5. Signal C: citation check

- Does the chunk the claim cites actually contain its best supporting evidence? This catches "right fact, wrong source" and fabricated citations.

### 6. Signal D: LLM judge (`judge.py`, optional)

- A JSON-mode prompt returns `{verdict, evidence_quote, reason}`. The quote is checked to exist verbatim in the context, so the judge can't hallucinate its evidence either.

### 7. Aggregation (`checker.py`)

- Any numeric `mismatch`, a direction or period mismatch, or P(contradict) ≥ 0.6 gives **contradicted**.
- All numbers `match` and P(entail) ≥ 0.55 gives **supported**.
- Anything else is **unverifiable**.
- Risk: start with simple weights for a readable baseline, then fit a logistic-regression calibrator on the benchmark's dev split. The fitted weights double as an interpretability table for the README.
- Report: per-claim results plus `faithfulness` (share supported), `hallucination_rate`, `max_risk`, and a `flagged` boolean.

**Done when:** unit tests cover each signal, including tricky number formats (`(1,234)` as a negative, `$0.92 per diluted share`, `12.3 percent`, `150 basis points`).

## Evaluation benchmark

The benchmark is built from the corpus itself. Take real numeric sentences from the filings as true claims, then corrupt them in controlled ways to create labelled hallucinations. That gives about 1,500 labelled claims with known error types at no labelling cost, plus a small hand-labelled set to check the synthetic results.

### Building it (`eval/build_benchmark.py`)

- Sample about 500 sentences and table rows that contain at least one number, stratified by company and Item.
- Positives (label = supported): the original sentence, and a light paraphrase (template or LLM rewrite with the numbers kept).
- Negatives (label = hallucinated), one perturbation type each:

| Perturbation | Example | Tests |
|---|---|---|
| Number change | 391,035 → 412,880 (±5–40%) | numeric verifier |
| Scale swap | million → billion | unit normalisation |
| Period swap | fiscal 2024 → fiscal 2023 | period check |
| Entity swap | Services → Wearables segment | NLI / evidence alignment |
| Direction flip | increased → decreased | direction check |
| Fabrication | plausible sentence not in any filing | unverifiable path |
| Wrong citation | right fact, cites a wrong chunk | citation check |

- Store each item as JSONL: `claim, label, perturbation, context_chunk_ids, source_sentence`. Use a fixed seed, and split dev/test 30/70 by company so tuning never sees the test companies.
- Real-world set: run 60 questions through Ollama (a small model) and Claude, then hand-label about 200 claims. Report results on this set separately, since it is the honest check on synthetic-to-real transfer.

### Metrics (`eval/run_eval.py`)

- Detector: precision, recall and F1 for the hallucinated class, AUROC and AUPRC on risk, a confusion matrix, and recall per perturbation type.
- Ablations: numeric only, NLI only, numeric + NLI, + citation, + LLM judge, and lexical vs. DeBERTa NLI.
- Baselines: a raw NLI threshold, and a RAGAS-style LLM faithfulness score.
- End-to-end RAG: faithfulness and answer correctness per LLM backend (offline, Ollama 8B, Claude), so you can show "the 8B model hallucinates X%, and the checker catches Y% of it".
- Latency: p50/p95 per stage on CPU.

**Output:** `eval/reports/<date>.json` plus a Markdown report with tables, a ROC curve and a per-type recall bar chart, linked from the README.

**Done when:** a single `make eval` regenerates every number in the README from scratch.

## API, UI, Docker and CI

The system ships as 3 containers: the API, the Streamlit UI, and an optional Ollama container. One `docker compose up` gives a working demo on the sample corpus.

### FastAPI (`finrag/api/main.py`)

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | none | status, index size, LLM name |
| `POST /ingest` | folder path or uploaded files | chunks added, time taken |
| `POST /query` | question, k, ticker/year filters, `check: bool` | answer, sources, CheckReport |
| `POST /check` | answer + context passages | CheckReport only (bring-your-own RAG) |
| `GET /metrics` | none | request count and latency per stage |

Load the index once at startup through a lifespan handler. Use Pydantic schemas for every response, so `/docs` is self-documenting. Add structured JSON logging and a timing breakdown per stage in each response.

### Streamlit (`app/streamlit_app.py`)

- Sidebar: LLM provider and model, ticker and year filters, k, and toggles for the checker signals.
- Main panel: the answer with each claim highlighted green (supported), red (contradicted) or amber (unverifiable). Hovering shows the risk.
- An expander per claim: best evidence sentence with the matched numbers highlighted, the numeric check table, NLI scores and the citation result.
- A sources tab: retrieved chunks with BM25 and dense ranks.
- A "Check my own answer" tab: paste any answer and context and get a report.
- An "Inject a hallucination" button that perturbs the answer live, the best demo moment.

### Docker

- Multi-stage `Dockerfile` on `python:3.11-slim`. Build arg `EXTRAS=api,ui` (light) or `api,ui,ml` (full, with models pre-downloaded at build time).
- `docker-compose.yml`: `api` (port 8000), `ui` (port 8501, calls the API), and `ollama` under a profile. Mount the index as a volume.

### CI (GitHub Actions)

- ruff, then pytest in offline mode, then build the image. A small eval smoke test on the sample corpus fails the build if detector F1 drops below a set floor.

**Done when:** a fresh clone followed by `docker compose up` gives a working UI at localhost:8501 without any API key.

## Roadmap

The build runs in 7 phases over about 4 weeks of part-time work. Each phase ends with a demoable result and a gate to pass before you move on. Build the offline path first, so every phase is testable without keys.

1. **Phase 0: Skeleton (day 1–2).** pyproject with extras, `config.py`, `schemas.py`, `text.py`, ruff, pytest and the CI workflow.
   - Gate: `pytest` and `ruff` pass in CI on an empty test suite.
2. **Phase 1: Data and ingestion (days 3–6).** `download_edgar.py`, the EDGAR parser, Item splitting, the table-aware chunker, the loader, and the fictional sample corpus.
   - Gate: 20 real 10-Ks ingested, the chunk count and per-Item counts logged, and parser tests green.
3. **Phase 2: Retrieval (days 7–10).** BM25, LSA and BGE embedders, the hybrid index with RRF, query routing, persistence, an optional re-ranker, and the 50-question retrieval eval.
   - Gate: hybrid Recall@6 beats BM25-only and dense-only, with the numbers recorded.
4. **Phase 3: Generation (days 11–12).** 4 LLM providers, the cited-answer prompt, the pipeline, and the CLI `finrag ask`.
   - Gate: the same question answered by offline, Ollama and one API model, each with citations.
5. **Phase 4: Hallucination checker (days 13–18).** Claims, the numeric verifier (the largest piece), NLI with fallback, the citation check, the optional judge, and aggregation. CLI `finrag check`.
   - Gate: 30+ unit tests on number formats and signals, and the checker flags a hand-made wrong-number answer.
6. **Phase 5: Benchmark and eval (days 19–23).** Perturbation generator, dev/test split, metrics, ablations, calibration, a 200-claim real-world hand-labelled set, and a Markdown report.
   - Gate: `make eval` reproduces every metric, with per-perturbation recall reported and the weak spots written up honestly.
7. **Phase 6: Productise (days 24–28).** FastAPI, Streamlit UI, Docker, compose, README, architecture doc, a demo GIF or Loom, and optionally a deploy to Hugging Face Spaces or Render.
   - Gate: a fresh clone and `docker compose up` give the working demo with no keys.

**Suggested targets** (set them now, revise after the first eval run): retrieval Recall@6 ≥ 0.85 with hybrid; detector F1 ≥ 0.85 on synthetic test and ≥ 0.70 on the real hand-labelled set; numeric-perturbation recall ≥ 0.95; checker p95 latency under 1.5 s per answer on CPU with DeBERTa-small.

## Claude Code prompts

Feed Claude Code one phase at a time. Save this doc as `docs/PLAN.md` in the repo first, so each prompt can point to it. Start each session in plan mode, review the plan, then let it implement and run the tests before you move on.

### Kick-off (once)

```
Read docs/PLAN.md. Create CLAUDE.md summarising the architecture, conventions
(Python 3.11, type hints, pydantic models in finrag/schemas.py, httpx not
vendor SDKs, every neural component must have an offline fallback), and
commands (make test, make eval). Then do Phase 0 only.
```

### Phase 1

```
Implement Phase 1 from docs/PLAN.md: scripts/download_edgar.py (SEC User-Agent
from env SEC_USER_AGENT, rate limit 10 req/s), finrag/ingest/{edgar,chunker,loader}.py
and a fictional 2-company sample corpus in data/sample/. Tables must never be
split mid-row and must carry their units caption. Add tests with a small
EDGAR-style HTML fixture. Run pytest.
```

### Phase 2

```
Implement Phase 2: BM25, LSA + sentence-transformers embedders, HybridIndex
with RRF, ticker hard-filter, fiscal-year soft boost, save/load, optional
cross-encoder reranker. Write eval/questions.jsonl (50 questions with gold
evidence strings) and eval/retrieval_eval.py reporting Recall@1/3/6, MRR,
nDCG for bm25/dense/hybrid/hybrid+rerank.
```

### Phase 3

```
Implement Phase 3: finrag/llm/providers.py (anthropic, openai-compatible,
ollama, offline extractive) behind LLM.complete(), finrag/generation.py with
the citation prompt rules in the plan, finrag/pipeline.py, and CLI `finrag
ask`. Retries with backoff on 429/5xx. Tests use the offline provider only.
```

### Phase 4

```
Implement Phase 4, the hallucination checker, exactly as specified in
docs/PLAN.md: claims.py, numeric.py (currency+scale, %, bps, per-share,
parentheses negatives, rounding-precision tolerance, direction and period
checks), nli.py (DeBERTa + lexical fallback), citation check, optional
judge.py with verbatim-quote validation, checker.py aggregation. Write at
least 30 unit tests, starting with numeric.py. CLI `finrag check`.
```

### Phase 5

```
Implement Phase 5: eval/build_benchmark.py with the 7 perturbation types
(fixed seed, dev/test split by company), eval/run_eval.py with P/R/F1, AUROC,
AUPRC, per-perturbation recall, ablations and baselines, logistic-regression
risk calibration on dev only, and a Markdown + JSON report with ROC and
per-type recall plots. Add `make eval`.
```

### Phase 6

```
Implement Phase 6: FastAPI app with the endpoints in the plan, Streamlit UI
with claim highlighting and an 'inject a hallucination' button, multi-stage
Dockerfile, docker-compose (api, ui, ollama profile), GitHub Actions CI with
an eval smoke test. Then write README.md and docs/ARCHITECTURE.md with a
mermaid diagram and the real numbers from the latest eval report.
```

**Tips:** commit after each green phase. Ask Claude Code to explain any numeric-parsing regex it writes, because you will be asked about it in interviews. Never let it hard-code benchmark numbers into the README; they must come from the report.

## Risks, stretch goals and presentation

The biggest risk is a benchmark that only measures what the checker was built to catch. The hand-labelled real-world set is the guard against that, so don't skip it.

### Risks and mitigations

| Risk | Mitigation |
|---|---|
| Synthetic perturbations are easier than real hallucinations | Report the real hand-labelled set separately, and discuss the gap openly |
| EDGAR HTML varies a lot by filer | Test the parser on all 20 filings; fall back to a single "Full document" section |
| Number matching gives false positives (e.g. a year read as a value) | Type-aware extraction, context-window matching, and dedicated unit tests |
| Computed claims ("margin was 46%") are absent from the text | Add a light calculator check for ratios and growth from two cited numbers (stretch) |
| DeBERTa is slow on CPU | Use DeBERTa-small, batch per answer, and cache evidence pairs |
| API costs during eval | Develop on offline and Ollama; run paid models once for the final table |

### Stretch goals

- Use XBRL `companyfacts` as a structured truth source: verify claims against tagged values, not just text.
- Self-correction loop: regenerate when contradicted claims appear, passing the checker's evidence back, and measure the drop in hallucination rate.
- Token-level span highlighting with a fine-tuned token classifier.
- Multi-hop questions across years ("How did gross margin change from FY2023 to FY2024?").
- Comparison with a published faithfulness framework (RAGAS faithfulness or a FinanceBench-style subset).

### Portfolio presentation

- README top section: a one-line pitch, the demo GIF, the headline results table, and the architecture diagram.
- A "Findings" section: which error types are hardest, how much each signal adds, and the synthetic-vs-real gap.
- A 2-minute Loom: ask a question, show the checker flag a wrong number, inject a hallucination live.
- Optional blog post: "Catching numeric hallucinations in financial RAG."
- Resume bullet template: *Built a hybrid RAG system over 20 SEC 10-K filings with a multi-signal hallucination detector (numeric verification + NLI + citation checks), reaching [F1] on a [N]-claim benchmark and catching [X]% of hallucinations from an 8B local LLM; shipped as FastAPI + Streamlit in Docker.* Fill in the brackets with your real numbers.
