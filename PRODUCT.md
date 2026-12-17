# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Primary: hiring reviewers (recruiters and ML/AI hiring managers) judging FinRAG-Guard as a portfolio
project. They meet it in a screen-shared or local live demo on a laptop (`docker compose up`), or as
screenshots and a short GIF in the GitHub README. They give it a few minutes at most and are not
finance specialists.

Secondary (not designed for first): analysts reading 10-K filings, and RAG engineers auditing their
own system's answers through "Check my own answer".

## Product Purpose

Answer questions about SEC 10-K filings with a citation after every sentence, then check every claim
against the cited sources and label it supported, contradicted or unverifiable with a 0-1 risk
score. Success for the demo: within the first minute a reviewer sees the checker catch a
hallucination and explain why, claim by claim.

## Positioning

The checker is the product, not the chatbot. It is domain-specific: a numeric verifier that knows
fiscal years, scales (million/billion), per-share rows, prior-year "from" figures and negative
parentheses, so a changed number is caught as a contradiction with the evidence figure shown, not
just a low similarity score. It takes `(answer, context)` and can audit any RAG system.

## Operating Context

- Streamlit UI (`app/streamlit_app.py`) that talks only to the FastAPI service (`finrag/api`);
  pure HTML helpers in `finrag/render.py`.
- Runs fully offline with no API key (extractive answerer, lexical NLI, LSA retrieval); hosted LLM
  providers are optional.
- Real index: 20 filings, 10 companies (AAPL, AMZN, JNJ, JPM, KO, MSFT, NVDA, TSLA, WMT, XOM), fiscal
  years 2024-2026. Fresh clone without an index falls back to 2 fictional sample filings (BLFN, NWRB).
- Core flows: Ask -> read verdicts -> open a claim's evidence; Inject a hallucination (number, scale,
  year or direction change) -> see it flagged; Check my own answer (paste answer + passages or a
  question); Sources (retrieved chunks with BM25/dense ranks).

## Capabilities and Constraints

- Must stay a Streamlit app; the UI never imports the index or checker directly (only `inject()` and
  render helpers run in the UI process).
- Verdict vocabulary is fixed: supported / contradicted / unverifiable; risk 0-1; faithfulness =
  share of supported claims.
- The offline extractive answerer copies sentences or table rows verbatim, so answers can read as
  raw filing text ("Diluted earnings per share: 7.46 (2025); 6.08 (2024)").
- Latency is small (tens of ms offline), so loading states are brief.
- Benchmark numbers shown anywhere must come from `eval/reports/`, never typed in.

## Brand Commitments

Name: FinRAG-Guard. No logo or brand assets exist. Voice in the existing copy is plain and precise.

## Evidence on Hand

- Generated eval report and SVG charts in `eval/reports/`; headline numbers in README between
  `<!-- headline:* -->` markers.
- No demo GIF yet. No testimonials, users or deployments exist; do not invent any.

## Product Principles

1. Show the catch: the path from answer to flagged claim to evidence must be obvious and fast.
2. Every verdict is explained: the number, the evidence figure, the source passage.
3. Honest by construction: show what was checked and what could not be verified; never overstate.
4. Works with no setup: the offline path is the default experience, not a degraded one.

## Accessibility & Inclusion

Verdicts carry a mark (✓ ✗ ?) and a label as well as colour, so they never rely on colour alone.
Must read well in screenshots and on a shared screen (legible at a distance, sufficient contrast).
