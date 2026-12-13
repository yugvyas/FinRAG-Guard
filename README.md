# FinRAG-Guard

Domain-specific RAG over SEC 10-K filings, with a hallucination checker that labels every claim in
an answer as **supported**, **contradicted** or **unverifiable**, with a risk score and the evidence
behind it.

> Work in progress. See [docs/PLAN.md](docs/PLAN.md) for the full design and roadmap.
> Results will be added here from `eval/reports/` once the benchmark exists (Phase 5).

## Quick start

```bash
make install   # Python 3.11 venv with the core package and dev tools (needs uv)
make test
make lint
```

Everything runs offline by default. Copy `.env.example` to `.env` to switch on API or local models.
