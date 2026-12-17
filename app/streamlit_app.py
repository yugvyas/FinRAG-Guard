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
    APP_CSS,
    answer_text,
    brand,
    claim_lines,
    source_lines,
    summary_band,
)
from finrag.schemas import (
    CheckReport,
    CheckResponse,
    HealthResponse,
    Injection,
    RAGAnswer,
)

SETTINGS = get_settings()
API_URL = SETTINGS.api_url.rstrip("/")
PROVIDERS = ["offline", "ollama", "anthropic", "openai"]
SAMPLE_QUESTION = "What was Bluefin's fuel expense in 2024?"  # the bundled sample filings
REAL_QUESTION = "What was Tesla's total revenue in 2024?"

st.set_page_config(page_title="FinRAG-Guard", page_icon=":material/fact_check:", layout="wide")
st.html(APP_CSS)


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


def show_checked(
    answer: str,
    report: CheckReport,
    timings: dict[str, float],
    *,
    llm: str | None = None,
    injection: Injection | None = None,
) -> None:
    """Summary band, then one form line per claim, then the answer as written."""
    st.html(summary_band(report.faithfulness, report.max_risk, report.flagged, timings))
    st.html(claim_lines(report.claims, report.risk_threshold, injection))
    st.html(answer_text(answer, report.claims, llm))


# --------------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------------

info = health()
on_sample = info is None or "BLFN" in info.tickers

with st.sidebar:
    st.html(brand(info.chunks if info else None, info.filings if info else None,
                  info.llm if info else None))  # fmt: skip
    server_provider = info.llm.split(":")[0] if info else "offline"
    provider = st.selectbox(
        "LLM provider", PROVIDERS, index=PROVIDERS.index(server_provider)
        if server_provider in PROVIDERS else 0,
        help="API keys live on the API server (.env), never in the browser.",
    )  # fmt: skip
    model = st.text_input("Model", placeholder="provider default") or None
    tickers = st.multiselect("Companies", info.tickers if info else [], placeholder="All")
    years = st.multiselect("Fiscal years", info.fiscal_years if info else [], placeholder="All")
    k = st.slider("Chunks to retrieve", 1, 12, SETTINGS.top_k)
    st.html('<p class="fg-field">Checker signals</p>')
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

st.html(
    '<p class="fg-lead">Ask about a 10-K. Every claim in the answer becomes a numbered line, '
    "checked against the passage it cites. Then <b>inject a hallucination</b> and watch the "
    "changed line get caught.</p>"
)
ask_tab, sources_tab, own_tab = st.tabs(["Ask", "Sources", "Check my own answer"])

with ask_tab:
    with st.form("ask", border=False, enter_to_submit=True):
        q_col, b_col = st.columns([6, 1], vertical_alignment="bottom")
        question = q_col.text_input(
            "Question", value=SAMPLE_QUESTION if on_sample else REAL_QUESTION
        )
        asked = b_col.form_submit_button("Ask", type="primary", use_container_width=True)
    # First visit: answer the default question straight away when it is free and instant
    # (offline provider), so the page opens on checked lines rather than an empty form.
    if info is not None and provider == "offline" and not st.session_state.get("auto_asked"):
        st.session_state["auto_asked"] = True
        asked = asked or "result" not in st.session_state
    if asked and question.strip():
        with st.spinner("Retrieving, answering and checking..."):
            data = call("POST", "/query", json={
                "question": question, "k": k, "tickers": tickers or None,
                "fiscal_years": years or None, "provider": provider, "model": model,
                "signals": signals,
            })  # fmt: skip
        if data:
            st.session_state["result"] = data
            st.session_state.pop("injected", None)

    if "result" not in st.session_state:
        st.html(
            '<p class="fg-empty">The answer appears here as checked lines: one per claim, '
            "with its verdict and risk.</p>"
        )
    else:
        result = RAGAnswer.model_validate(st.session_state["result"])
        injected = st.session_state.get("injected")

        if injected is None:
            if result.report is not None:
                show_checked(result.answer, result.report, result.timings_ms, llm=result.llm)
            else:
                st.write(result.answer)
        else:
            injection = Injection.model_validate(injected[0])
            checked = CheckResponse.model_validate(injected[1])
            show_checked(injection.answer, checked.report, checked.timings_ms,
                         llm=result.llm, injection=injection)  # fmt: skip

        st.html(
            '<p class="fg-step">Change one number, scale, year or direction in the answer, '
            "keep its citation, and check it again.</p>"
        )
        i_col, r_col, _ = st.columns([2, 2, 5])
        label = "Inject another" if injected else "Inject a hallucination"
        if i_col.button(label, type="primary", use_container_width=True):
            injection = inject(result.answer, seed=random.randrange(1_000_000))
            if injection is None:
                st.warning("Nothing in this answer states a number, year or direction to change.")
            else:
                data = call("POST", "/check", json={
                    "answer": injection.answer,
                    "context": [r.chunk.model_dump(mode="json") for r in result.sources],
                    "signals": signals,
                })  # fmt: skip
                if data:
                    st.session_state["injected"] = (injection.model_dump(), data)
                    st.rerun()
        if injected and r_col.button("Back to the original", use_container_width=True):
            st.session_state.pop("injected", None)
            st.rerun()

with sources_tab:
    if "result" in st.session_state:
        st.html(source_lines(RAGAnswer.model_validate(st.session_state["result"]).sources))
    else:
        st.html(
            '<p class="fg-empty">Ask a question to see the retrieved chunks, with their BM25 '
            "and dense ranks.</p>"
        )

with own_tab:
    st.html(
        '<p class="fg-lead">Paste an answer from any RAG system, with <b>[n]</b> citations, '
        "plus either its context passages or a question to retrieve context from this "
        "index.</p>"
    )
    example = (
        "Bluefin's fuel expense was $512 million in 2024 [1]."
        if on_sample
        else "Apple's diluted EPS was $8.12 in fiscal 2025 [1]."
    )
    with st.form("own", border=False):
        own_answer = st.text_area(
            "Answer (an example with a wrong figure; edit it)", value=example, height=110
        )
        c_col, q_col = st.columns([3, 2])
        own_context = c_col.text_area(
            "Context passages, in [n] order, separated by a blank line", height=150,
            placeholder="Optional. Leave empty to retrieve context with the question.",
        )  # fmt: skip
        own_question = q_col.text_input(
            "Question to retrieve context", placeholder="Defaults to the answer itself"
        )
        checked_own = st.form_submit_button("Check answer", type="primary")
    if checked_own and not own_answer.strip():
        st.warning("Paste an answer to check first.")
    elif checked_own:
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
            if checked.sources:
                st.html('<h3 class="fg-subhead">Context used</h3>')
                st.html(source_lines(checked.sources))
