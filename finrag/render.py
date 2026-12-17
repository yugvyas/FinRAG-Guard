"""HTML for the UI: a checked answer as numbered form lines, with verdict boxes and risk bars.

Pure functions (no Streamlit import), so the UI's rendering is unit-tested. The look is "The
Filing Form": one cobalt ink on white stock, every claim a numbered line with three verdict boxes.
Verdicts are never shown by colour alone: the filled box sits in a fixed column, carries a drawn
mark (check, cross, question) and a screen-reader label, and hovering a sentence shows its verdict
and risk. ``APP_CSS`` styles both these fragments and Streamlit's own widgets; the colours match
``.streamlit/config.toml``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path

from finrag.schemas import ClaimResult, Evidence, Injection, NumericCheck, RetrievedChunk, Verdict
from finrag.text import split_sentences

INK = "#2340A8"  # the dropout ink: sidebar, summary band, rules, labels
INK_TINT = "#D9E0F5"
INK_WASH = "#EEF1FA"
STOCK = "#FBFCFE"  # page ground
ENTRY = "#15171C"  # entries and the action colour
MUTED = "#4A5168"

# Verdict -> (solid colour, wash, label). Solid fills the verdict box; wash tints hover/marks.
STYLE = {
    Verdict.SUPPORTED: ("#1E7A46", "#E3F2E9", "supported"),
    Verdict.CONTRADICTED: ("#C2321F", "#FBE6E2", "contradicted"),
    Verdict.UNVERIFIABLE: ("#A86F00", "#FBF0D9", "unverifiable"),
}
COLUMNS = (Verdict.SUPPORTED, Verdict.CONTRADICTED, Verdict.UNVERIFIABLE)
_SEVERITY = {Verdict.SUPPORTED: 0, Verdict.UNVERIFIABLE: 1, Verdict.CONTRADICTED: 2}

# Drawn marks: Streamlit's HTML sanitizer strips inline SVG, so each mark is an empty element
# that app.css paints with an SVG mask (fg-mark m-<verdict>, fg-chev). No glyph or emoji stands
# in for an icon.
_CHEVRON = '<i class="fg-chev" aria-hidden="true"></i>'


def mark(verdict: Verdict) -> str:
    """The verdict's drawn mark (check, cross or question), coloured by ``currentColor``."""
    return f'<i class="fg-mark m-{verdict.value}" aria-hidden="true"></i>'


def sentence_verdicts(claims: Sequence[ClaimResult]) -> dict[int, tuple[Verdict, float]]:
    """Worst verdict and highest risk per answer sentence (one sentence can hold several
    claims when claim decomposition is on)."""
    out: dict[int, tuple[Verdict, float]] = {}
    for c in claims:
        prev = out.get(c.sentence)
        if prev is None or (_SEVERITY[c.verdict], c.risk) > (_SEVERITY[prev[0]], prev[1]):
            out[c.sentence] = (c.verdict, c.risk)
    return out


def badge(verdict: Verdict) -> str:
    """A small filled verdict label: box mark plus word."""
    solid, _, label = STYLE[verdict]
    return (
        f'<span class="fg-badge" style="--v:{solid}">'
        f'<span class="fg-box on">{mark(verdict)}</span>{label}</span>'
    )


def highlight_answer(answer: str, claims: Sequence[ClaimResult]) -> str:
    """The answer as HTML, each checked sentence underlined in its verdict colour, ending in its
    drawn mark, with a hover title; unchecked sentences stay plain."""
    verdicts = sentence_verdicts(claims)
    parts = []
    for i, sentence in enumerate(split_sentences(answer)):
        text = escape(sentence)
        if i in verdicts:
            verdict, risk = verdicts[i]
            solid, wash, label = STYLE[verdict]
            text = (
                f'<span class="fg-said" title="{label}, risk {risk:.2f}" '
                f'style="--v:{solid};--w:{wash}">{text}{mark(verdict)}'
                f'<span class="fg-sr"> ({label})</span></span>'
            )
        parts.append(text)
    return " ".join(parts)


def _number_pattern(text: str) -> str:
    """Regex for a printed number that also matches it without thousands separators."""
    digits = re.escape(text.replace(",", ""))
    return digits if "," not in text else f"(?:{re.escape(text)}|{digits})"


def highlight_numbers(text: str, numbers: Sequence[str], conflicts: Sequence[str] = ()) -> str:
    """``text`` as HTML with each of ``numbers`` (as written, e.g. "455" or "1,245") marked,
    and each of ``conflicts`` (evidence figures a claim number disagrees with) marked as a
    conflict. Only whole numbers match: "45" doesn't light up inside "455"."""
    bad = {n for n in conflicts if n and re.search(r"\d", n)}
    wanted = sorted({n for n in numbers if n and re.search(r"\d", n)} | bad, key=len, reverse=True)
    if not wanted:
        return escape(text)
    # Digits not touching other digits (or a decimal point followed by a digit).
    pattern = re.compile(
        r"(?<![\d.,])(?:" + "|".join(_number_pattern(n) for n in wanted) + r")(?![\d]|[.,]\d)"
    )
    out, last = [], 0
    for m in pattern.finditer(text):
        out.append(escape(text[last : m.start()]))
        hit = m.group(0)
        cls = ' class="fg-conflict"' if hit in bad or hit.replace(",", "") in bad else ""
        out.append(f"<mark{cls}>{escape(hit)}</mark>")
        last = m.end()
    out.append(escape(text[last:]))
    return "".join(out)


def bare_number(quantity: str) -> str:
    """The digits of a quantity as written: "$1,245 million" → "1,245", "(5.2)%" → "5.2"."""
    m = re.search(r"\d[\d,]*(?:\.\d+)?", quantity)
    return m.group(0) if m else ""


def printed_forms(value: float) -> list[str]:
    """How a normalised value may be printed in a filing: as is, or in thousands, millions or
    billions (the unit stated once in a caption). 7.8453e10 -> ["78,453", "78.453", ...]."""
    forms = []
    for scale in (1.0, 1e3, 1e6, 1e9):
        v = abs(value) / scale
        if v < 1:
            continue
        for decimals in range(4):
            if abs(v - round(v, decimals)) < 1e-9 * max(1.0, v):
                forms.append(f"{v:,.{decimals}f}")
                break
    return forms


def format_value(value: float | None, kind: str) -> str:
    """A normalised value for people: 4.55e8 → "455 million", 41.2 (percent) → "41.2%"."""
    if value is None:
        return ""
    unit = {"percent": "%", "bps": " bps"}.get(kind, "")
    for scale, word in ((1e12, " trillion"), (1e9, " billion"), (1e6, " million")):
        if kind in ("currency", "count") and abs(value) >= scale:
            return f"{value / scale:,.6g}{word}"
    return f"{value:,.6g}{unit}"


_SCALE_WORD = re.compile(r"\b(?:thousand|million|billion|trillion)\b", re.IGNORECASE)


def evidence_as_claimed(check: NumericCheck) -> str:
    """The evidence value printed the way the claim prints its own: a table row read "in
    millions" gives 85,440 vs 71,462, not 85,440 vs "71.462 billion". Picks the printed form
    closest in size to the claim's digits (the claim may or may not carry the caption scale)."""
    bare = bare_number(check.claim_text)
    forms = printed_forms(check.evidence_value) if check.evidence_value is not None else []
    if _SCALE_WORD.search(check.claim_text) or not forms or not float(bare.replace(",", "") or 0):
        # The claim states its own scale ("$97.69 million"): show the evidence's true size,
        # or a scale swap would read as a match.
        sign = "$" if "$" in check.claim_text else ""
        return sign + format_value(check.evidence_value, check.kind)
    target = math.log10(float(bare.replace(",", "")))
    best = min(forms, key=lambda f: abs(math.log10(float(f.replace(",", ""))) - target))
    return check.claim_text.replace(bare, best, 1)


KIND_LABEL = {"count": "number", "per_share": "per share", "bps": "basis points"}


def numeric_rows(checks: Sequence[NumericCheck]) -> list[dict[str, str]]:
    """The numeric check table: one row per quantity in the claim, with the evidence value
    it was compared to (printed like the claim's) and the evidence sentence it came from."""
    return [
        {
            "claim value": c.claim_text,
            "kind": c.kind,
            "status": c.status.value,
            "evidence value": evidence_as_claimed(c),
            "evidence": c.evidence_text or "",
        }
        for c in checks
    ]


# --------------------------------------------------------------------------------------------
# Form fragments
# --------------------------------------------------------------------------------------------


def summary_band(
    faithfulness: float, max_risk: float, flagged: bool, timings: Mapping[str, float]
) -> str:
    """The solid ink band over the lines: faithfulness, max risk, flagged, total time."""
    split = ", ".join(f"{k} {v:.0f} ms" for k, v in timings.items())
    cells = [
        ("Faithfulness", f"{faithfulness:.0%}", "Share of claims the sources support"),
        ("Max risk", f"{max_risk:.2f}", "Highest hallucination risk of any claim, 0 to 1"),
        ("Flagged", "Yes" if flagged else "No", "Any claim contradicted or over the threshold"),
        ("Time", f"{sum(timings.values()):.0f} ms", split),
    ]
    body = "".join(
        f'<div title="{escape(tip)}"><span>{name}</span><strong>{value}</strong></div>'
        for name, value, tip in cells
    )
    return f'<div class="fg-band" role="group" aria-label="Check summary">{body}</div>'


def risk_bar(risk: float, hot: bool) -> str:
    """The risk score and a bar ruled in tenths whose length is the exact score."""
    width = max(0.0, min(1.0, risk)) * 100
    return (
        f'<span class="fg-risk{" hot" if hot else ""}">{risk:.2f}'
        f'<span class="fg-bar"><i style="width:{width:.0f}%"></i></span></span>'
    )


def verdict_boxes(verdict: Verdict) -> str:
    """Three boxes in fixed columns; only the claim's verdict is filled."""
    cells = []
    for v in COLUMNS:
        solid = STYLE[v][0]
        if v is verdict:
            cells.append(
                f'<span class="fg-cell"><span class="fg-box on" style="--v:{solid}">'
                f"{mark(v)}</span></span>"
            )
        else:
            cells.append('<span class="fg-cell"><span class="fg-box"></span></span>')
    return "".join(cells)


def _evidence_html(
    evidence: Sequence[Evidence], numbers: Sequence[str], conflicts: Sequence[str]
) -> str:
    rows = []
    for ev in evidence:
        where = f"[{ev.source_index}]" if ev.source_index else escape(ev.chunk_id)
        rows.append(
            f'<li><span class="fg-src">{where}</span>'
            f"<span>{highlight_numbers(ev.text, numbers, conflicts)}</span></li>"
        )
    return f'<ul class="fg-evidence">{"".join(rows)}</ul>'


def _numeric_html(checks: Sequence[NumericCheck]) -> str:
    head = "".join(f"<th>{h}</th>" for h in ("Claim value", "Kind", "Result", "Evidence value"))
    body = []
    for c in checks:
        body.append(
            f'<tr class="st-{c.status.value}"><td>{escape(c.claim_text)}</td>'
            f"<td>{escape(KIND_LABEL.get(c.kind, c.kind))}</td><td>{c.status.value}</td>"
            f"<td>{escape(evidence_as_claimed(c)) or '&ndash;'}</td></tr>"
        )
    return f'<table class="fg-numeric"><tr>{head}</tr>{"".join(body)}</table>'


def _reason_html(reason: str) -> str:
    """One checker reason, "kind: message: [n] quote", as a labelled line. The quote is cut:
    the evidence list right below shows it with the numbers marked."""
    kind, _, message = reason.partition(": ")
    if not message:
        kind, message = "", reason
    message = message.split(": [", 1)[0]

    # "the evidence 97.69 (scaled 9.769e+10)" -> "the evidence 97.69 billion"; a figure printed
    # in a scaled table keeps its size in words: "78,453 (78.453 billion)".
    def _scaled(m: re.Match[str]) -> str:
        words = format_value(float(m.group(2)), "count")
        return words if words.startswith(m.group(1) + " ") else f"{m.group(1)} ({words})"

    message = re.sub(r"(\d[\d,.]*) \(scaled ([-\d.e+]+)\)", _scaled, message)
    label = f"<b>{escape(kind.capitalize())}</b>" if kind else ""
    return f"<li>{label}{escape(message)}</li>"


def claim_detail(claim: ClaimResult) -> str:
    """What opens under a line: the reasons, best evidence with the claim's numbers marked,
    the numeric checks and the NLI / citation / judge signals."""
    parts = []
    if any(not r.startswith("nli:") for r in claim.reasons):
        items = "".join(_reason_html(r) for r in claim.reasons if not r.startswith("nli:"))
        parts.append(f'<h4>Why</h4><ul class="fg-reasons">{items}</ul>')
    numbers = [bare_number(c.claim_text) for c in claim.numeric]
    if claim.evidence:
        # The evidence figure each mismatched number was compared to, as the filing may print
        # it (tables state units in a caption: 7.8453e10 is printed "78,453").
        conflicts = [
            form
            for c in claim.numeric
            if c.status.value == "mismatch" and c.evidence_value is not None
            for form in printed_forms(c.evidence_value)
        ]
        parts.append("<h4>Best evidence</h4>" + _evidence_html(claim.evidence, numbers, conflicts))
    if claim.numeric:
        parts.append("<h4>Numbers</h4>" + _numeric_html(claim.numeric))
    facts = []
    if claim.nli_entail is not None:
        contradict = claim.nli_contradict or 0.0
        facts.append(f"NLI entail {claim.nli_entail:.2f}, contradict {contradict:.2f}")
    if claim.citation_ok is not None:
        cites = ", ".join(f"[{n}]" for n in claim.cited_sources) or "none"
        facts.append(f"Citation {cites} {'supports it' if claim.citation_ok else 'does not'}")
    if claim.judge_verdict is not None:
        facts.append(f"LLM judge: {claim.judge_verdict.value} ({claim.judge_reason or ''})")
    if facts:
        parts.append(f'<p class="fg-facts">{escape(" · ".join(facts))}</p>')
    return "".join(parts) or '<p class="fg-facts">No evidence was found for this claim.</p>'


_HEAD = (
    '<div class="fg-head" aria-hidden="true"><span>Line</span><span>Claim, as answered</span>'
    "<span>Supported</span><span>Contradicted</span><span>Unverifiable</span>"
    "<span>Risk</span></div>"
)


def claim_lines(
    claims: Sequence[ClaimResult], threshold: float, injection: Injection | None = None
) -> str:
    """Every claim as a numbered form line: claim text, three verdict boxes, risk bar. A line
    opens (native ``<details>``) to its evidence; contradicted lines start open. The line an
    injection altered keeps its original text above it, struck through."""
    if not claims:
        return '<p class="fg-empty">No factual claims to check in this answer.</p>'
    lines = []
    for n, claim in enumerate(claims, 1):
        solid, _, label = STYLE[claim.verdict]
        altered = injection is not None and claim.sentence == injection.sentence
        claim_html = escape(claim.claim)
        if altered and injection is not None:
            kind = injection.kind.replace("_", " ")
            claim_html = (
                f'<span class="fg-struck-wrap"><span class="fg-struck">'
                f'<span class="fg-sr">Original: </span>{escape(injection.original)}</span></span>'
                f'<span class="fg-altered">Altered: {escape(kind)}</span>{claim_html}'
            )
        hot = claim.verdict is Verdict.CONTRADICTED or claim.risk >= threshold
        opened = " open" if claim.verdict is Verdict.CONTRADICTED else ""
        lines.append(
            f'<details class="fg-line{" is-altered" if altered else ""}"{opened} '
            f'style="--v:{solid}"><summary>'
            f'<span class="fg-n">{_CHEVRON}{n}</span>'
            f'<span class="fg-claim">{claim_html}'
            f'<span class="fg-sr">. Verdict: {label}, risk {claim.risk:.2f}.</span>'
            f'<span class="fg-vword" aria-hidden="true">{badge(claim.verdict)}</span></span>'
            f'<span class="fg-boxes" aria-hidden="true">{verdict_boxes(claim.verdict)}</span>'
            f"{risk_bar(claim.risk, hot)}</summary>"
            f'<div class="fg-detail">{claim_detail(claim)}</div></details>'
        )
    return f'<div class="fg-lines">{_HEAD}{"".join(lines)}</div>'


def answer_text(answer: str, claims: Sequence[ClaimResult], llm: str | None = None) -> str:
    """The answer as written, collapsed under the lines, sentences marked by verdict."""
    by = f" by {escape(llm)}" if llm else ""
    return (
        f'<details class="fg-prose"><summary>{_CHEVRON}'
        f"Full answer{by}</summary><p>{highlight_answer(answer, claims)}</p></details>"
    )


def source_lines(sources: Sequence[RetrievedChunk]) -> str:
    """Retrieved chunks as numbered lines: filing, section, BM25 and dense ranks; each opens
    to the chunk text."""
    if not sources:
        return '<p class="fg-empty">No sources were retrieved.</p>'
    head = (
        '<div class="fg-head fg-head-src" aria-hidden="true"><span>Source</span>'
        "<span>Filing and section</span><span>BM25 rank</span><span>Dense rank</span></div>"
    )
    rows = []
    for n, r in enumerate(sources, 1):
        c = r.chunk
        title = f"{c.ticker} · FY{c.fiscal_year} · Item {c.section}"
        if c.section_title:
            title += f" {c.section_title}"
        if c.is_table:
            title += " · table"
        caption = f'<p class="fg-facts">{escape(c.caption)}</p>' if c.caption else ""
        rows.append(
            f'<details class="fg-line fg-src-line"><summary>'
            f'<span class="fg-n">{_CHEVRON}[{n}]</span>'
            f'<span class="fg-claim">{escape(title)}</span>'
            f'<span class="fg-rank">{r.bm25_rank or "&ndash;"}</span>'
            f'<span class="fg-rank">{r.dense_rank or "&ndash;"}</span></summary>'
            f'<div class="fg-detail">{caption}<p class="fg-chunk">{escape(c.text)}</p></div>'
            f"</details>"
        )
    return f'<div class="fg-lines">{head}{"".join(rows)}</div>'


def brand(chunks: int | None, filings: int | None, llm: str | None) -> str:
    """The sidebar's name plate and index note."""
    note = (
        f"{chunks:,} chunks from {filings} filings · answers by {escape(llm or '')}"
        if chunks is not None
        else "API not reachable"
    )
    return (
        '<div class="fg-brand"><h1>FinRAG-Guard</h1>'
        f"<span>Claim checker for 10-K answers</span><small>{note}</small></div>"
    )


APP_CSS = f"<style>{Path(__file__).with_name('app.css').read_text()}</style>"
