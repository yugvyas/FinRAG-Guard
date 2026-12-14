"""FinRAG-Guard demo UI: ask, see every claim checked, inject a hallucination, audit any answer.

    streamlit run app/streamlit_app.py      # talks to the API at FINRAG_API_URL

The UI holds no model or index: everything goes through the FastAPI service, so the same UI
works against a local `finrag serve` or the docker-compose `api` container.
"""

from __future__ import annotations

import random
from typing import Any

import httpx
import streamlit as st

from finrag.config import get_settings
from finrag.hallucination.perturb import inject
from finrag.render import (
    badge,
    bare_number,
    highlight_answer,
    highlight_numbers,
    numeric_rows,
)
from finrag.schemas import (
    CheckReport,
    CheckResponse,
    ClaimResult,
    HealthResponse,
    RAGAnswer,
    RetrievedChunk,
)

SETTINGS = get_settings()
API_URL = SETTINGS.api_url.rstrip("/")
PROVIDERS = ["offline", "ollama", "anthropic", "openai"]
SAMPLE_QUESTION = "What was Bluefin's fuel expense in 2024?"  # the bundled sample filings
REAL_QUESTION = "What was Apple's diluted EPS in fiscal 2025?"

st.set_page_config(page_title="FinRAG-Guard", page_icon=":mag:", layout="wide")


# --------------------------------------------------------------------------------------------
# API access
# --------------------------------------------------------------------------------------------


@st.cache_resource
def _client() -> httpx.Client:
    return httpx.Client(base_url=API_URL, timeout=180.0)


def call(method: str, path: str, **kwargs: Any) -> dict[str, Any] | None:
    """One API call; shows the error in the page and returns None when it fails."""
    try:
        response = _client().request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        st.error(f"Can't reach the API at {API_URL} ({exc}). Start it with `finrag serve`.")
        return None
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        st.error(f"API error {response.status_code}: {detail}")
        return None
    data: dict[str, Any] = response.json()
    return data


@st.cache_data(ttl=30, show_spinner=False)
def health() -> HealthResponse | None:
    data = call("GET", "/health")
    return HealthResponse.model_validate(data) if data else None


# --------------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------------


def show_summary(report: CheckReport, timings: dict[str, float]) -> None:
    cols = st.columns(4)
    cols[0].metric("Faithfulness", f"{report.faithfulness:.0%}", help="Share of supported claims")
    cols[1].metric("Max risk", f"{report.max_risk:.2f}")
    cols[2].metric("Flagged", "yes" if report.flagged else "no")
    cols[3].metric("Time", f"{sum(timings.values()):.0f} ms",
                   help=", ".join(f"{k} {v:.0f} ms" for k, v in timings.items()))  # fmt: skip


def show_claim(claim: ClaimResult) -> None:
    title = f"{claim.verdict.value} · risk {claim.risk:.2f} · {claim.claim[:90]}"
    with st.expander(title, expanded=claim.verdict.value == "contradicted"):
        st.html(f"{badge(claim.verdict)} &nbsp; {highlight_numbers(claim.claim, [])}")
        # The claim's numbers, marked wherever the evidence prints them.
        numbers = [bare_number(c.claim_text) for c in claim.numeric]
        if claim.evidence:
            st.markdown("**Best evidence**")
            for ev in claim.evidence:
                where = f"[{ev.source_index}]" if ev.source_index else ev.chunk_id
                st.html(
                    f'<div style="margin:2px 0 6px 0"><code>{where}</code> '
                    f"{highlight_numbers(ev.text, numbers)}</div>"
                )
        if claim.numeric:
            st.markdown("**Numeric checks**")
            st.dataframe(numeric_rows(claim.numeric), hide_index=True, use_container_width=True)
        facts = []
        if claim.nli_entail is not None:
            facts.append(
                f"NLI entail {claim.nli_entail:.2f}, contradict {claim.nli_contradict:.2f}"
            )
        if claim.citation_ok is not None:
            cites = ", ".join(f"[{n}]" for n in claim.cited_sources) or "none"
            facts.append(
                f"citation {cites}: {'ok' if claim.citation_ok else 'does not support it'}"
            )
        if claim.judge_verdict is not None:
            facts.append(f"LLM judge: {claim.judge_verdict.value} ({claim.judge_reason})")
        if facts:
            st.caption(" · ".join(facts))
        if claim.reasons:
            st.caption("Reasons: " + "; ".join(claim.reasons))


def show_checked(answer: str, report: CheckReport, timings: dict[str, float]) -> None:
    show_summary(report, timings)
    st.html(f'<div style="font-size:1.05em">{highlight_answer(answer, report.claims)}</div>')
    if not report.claims:
        st.info("No factual claims to check in this answer.")
    for claim in report.claims:
        show_claim(claim)


def show_sources(sources: list[RetrievedChunk]) -> None:
    for n, r in enumerate(sources, 1):
        c = r.chunk
        ranks = f"BM25 rank {r.bm25_rank or '-'}, dense rank {r.dense_rank or '-'}"
        label = f"[{n}] {c.ticker} FY{c.fiscal_year} Item {c.section} · {ranks}"
        with st.expander(label):
            if c.caption:
                st.caption(c.caption)
            st.text(c.text)


# --------------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------------

st.title("FinRAG-Guard")
st.caption("Cited answers over SEC 10-K filings, with every claim checked against the sources.")

info = health()
with st.sidebar:
    st.header("Settings")
    server_provider = info.llm.split(":")[0] if info else "offline"
    provider = st.selectbox(
        "LLM provider", PROVIDERS, index=PROVIDERS.index(server_provider)
        if server_provider in PROVIDERS else 0,
        help="API keys live on the API server (.env), never in the browser.",
    )  # fmt: skip
    model = st.text_input("Model", placeholder="provider default") or None
    tickers = st.multiselect("Companies", info.tickers if info else [])
    years = st.multiselect("Fiscal years", info.fiscal_years if info else [])
    k = st.slider("Chunks to retrieve (k)", 1, 12, SETTINGS.top_k)
    st.subheader("Checker signals")
    signals = [
        name
        for name, default, help_text in [
            ("numeric", True, "Numbers, scales, years and directions against the evidence"),
            ("nli", True, "Entailment / contradiction against the best evidence sentences"),
            ("citation", True, "Do the cited sources support the claim?"),
            ("judge", False, "LLM judge: needs FINRAG_USE_LLM_JUDGE=true on the API"),
        ]
        if st.toggle(name, value=default, help=help_text)
    ]
    if info:
        st.caption(
            f"Index: {info.chunks:,} chunks from {info.filings} filings ({info.index_source}). "
            f"API LLM: {info.llm}."
        )

ask_tab, sources_tab, own_tab = st.tabs(["Ask", "Sources", "Check my own answer"])

with ask_tab:
    on_sample = info is None or "BLFN" in info.tickers
    question = st.text_input("Question", value=SAMPLE_QUESTION if on_sample else REAL_QUESTION)
    if st.button("Ask", type="primary") and question.strip():
        with st.spinner("Retrieving, answering and checking..."):
            data = call("POST", "/query", json={
                "question": question, "k": k, "tickers": tickers or None,
                "fiscal_years": years or None, "provider": provider, "model": model,
                "signals": signals,
            })  # fmt: skip
        if data:
            st.session_state["result"] = data
            st.session_state.pop("injected", None)

    if "result" in st.session_state:
        result = RAGAnswer.model_validate(st.session_state["result"])
        st.caption(f"Answered by {result.llm}")
        if result.report is not None:
            show_checked(result.answer, result.report, result.timings_ms)
        else:
            st.write(result.answer)

        st.divider()
        st.markdown(
            "**Inject a hallucination**: change one number, scale, year or direction in the "
            "answer, keep its citation, and check it again."
        )
        if st.button("Inject a hallucination"):
            injection = inject(result.answer, seed=random.randrange(1_000_000))
            if injection is None:
                st.warning("Nothing in this answer states a number to corrupt.")
            else:
                data = call("POST", "/check", json={
                    "answer": injection.answer,
                    "context": [r.chunk.model_dump(mode="json") for r in result.sources],
                    "signals": signals,
                })  # fmt: skip
                if data:
                    st.session_state["injected"] = (injection.model_dump(), data)
        if "injected" in st.session_state:
            raw_injection, raw_check = st.session_state["injected"]
            checked = CheckResponse.model_validate(raw_check)
            st.markdown(f"**{raw_injection['kind'].replace('_', ' ')}** in sentence "
                        f"{raw_injection['sentence'] + 1}:")  # fmt: skip
            st.html(
                f"<div><s>{highlight_numbers(raw_injection['original'], [])}</s><br>"
                f"&rarr; {highlight_numbers(raw_injection['corrupted'], [])}</div>"
            )
            show_checked(raw_injection["answer"], checked.report, checked.timings_ms)

with sources_tab:
    if "result" in st.session_state:
        show_sources(RAGAnswer.model_validate(st.session_state["result"]).sources)
    else:
        st.info("Ask a question to see the retrieved chunks and their BM25 and dense ranks.")

with own_tab:
    st.markdown(
        "Paste an answer from any RAG system, with `[n]` citations, and either its context "
        "passages or a question to retrieve context from this index."
    )
    example = (
        "Bluefin's fuel expense was $512 million in 2024 [1]."
        if on_sample
        else "Apple's diluted EPS was $8.12 in fiscal 2025 [1]."
    )
    own_answer = st.text_area("Answer", height=120, placeholder=example)
    own_context = st.text_area(
        "Context passages, in [n] order, separated by a blank line (optional)", height=160
    )
    own_question = st.text_input("...or a question to retrieve the context")
    if st.button("Check", type="primary") and own_answer.strip():
        passages = [p.strip() for p in own_context.split("\n\n") if p.strip()]
        body: dict[str, Any] = {"answer": own_answer, "signals": signals, "k": k}
        if passages:
            body["context"] = passages
        else:
            body["question"] = own_question or own_answer
            body["tickers"] = tickers or None
        data = call("POST", "/check", json=body)
        if data:
            checked = CheckResponse.model_validate(data)
            show_checked(own_answer, checked.report, checked.timings_ms)
            with st.expander("Context used"):
                show_sources(checked.sources)
