"""HTML for showing a checked answer: claims coloured by verdict, numbers marked in evidence.

Pure functions (no Streamlit import), so the UI's rendering is unit-tested. Verdicts are never
shown by colour alone: each highlighted sentence ends with a ✓ / ✗ / ? mark, and hovering it
shows the verdict and risk.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from html import escape

from finrag.schemas import ClaimResult, NumericCheck, Verdict
from finrag.text import split_sentences

# Background tints with dark text: readable in light and dark themes alike.
STYLE = {
    Verdict.SUPPORTED: ("#d3f2d9", "#0b4f1a", "✓"),
    Verdict.CONTRADICTED: ("#fbd3d3", "#7a1010", "✗"),
    Verdict.UNVERIFIABLE: ("#fde8b6", "#6b4a00", "?"),
}
_SEVERITY = {Verdict.SUPPORTED: 0, Verdict.UNVERIFIABLE: 1, Verdict.CONTRADICTED: 2}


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
    bg, fg, mark = STYLE[verdict]
    return (
        f'<span style="background:{bg};color:{fg};border-radius:4px;padding:1px 6px;'
        f'font-size:0.85em;font-weight:600">{mark} {verdict.value}</span>'
    )


def highlight_answer(answer: str, claims: Sequence[ClaimResult]) -> str:
    """The answer as HTML, each checked sentence tinted by its verdict with a hover title."""
    verdicts = sentence_verdicts(claims)
    parts = []
    for i, sentence in enumerate(split_sentences(answer)):
        text = escape(sentence)
        if i in verdicts:
            verdict, risk = verdicts[i]
            bg, fg, mark = STYLE[verdict]
            title = f"{verdict.value}, risk {risk:.2f}"
            text = (
                f'<span title="{title}" style="background:{bg};color:{fg};border-radius:4px;'
                f'padding:2px 4px;line-height:1.9">{text} <b>{mark}</b></span>'
            )
        parts.append(text)
    return " ".join(parts)


def _number_pattern(text: str) -> str:
    """Regex for a printed number that also matches it without thousands separators."""
    digits = re.escape(text.replace(",", ""))
    return digits if "," not in text else f"(?:{re.escape(text)}|{digits})"


def highlight_numbers(text: str, numbers: Sequence[str]) -> str:
    """``text`` as HTML with each of ``numbers`` (as written, e.g. "455" or "1,245") marked.
    Only whole numbers match: "45" doesn't light up inside "455"."""
    wanted = sorted({n for n in numbers if n and re.search(r"\d", n)}, key=len, reverse=True)
    if not wanted:
        return escape(text)
    # Digits not touching other digits (or a decimal point followed by a digit).
    pattern = re.compile(
        r"(?<![\d.,])(?:" + "|".join(_number_pattern(n) for n in wanted) + r")(?![\d]|[.,]\d)"
    )
    out, last = [], 0
    for m in pattern.finditer(text):
        out.append(escape(text[last : m.start()]))
        out.append(f'<mark style="background:#ffe58a;color:#3d2e00">{escape(m.group(0))}</mark>')
        last = m.end()
    out.append(escape(text[last:]))
    return "".join(out)


def bare_number(quantity: str) -> str:
    """The digits of a quantity as written: "$1,245 million" → "1,245", "(5.2)%" → "5.2"."""
    m = re.search(r"\d[\d,]*(?:\.\d+)?", quantity)
    return m.group(0) if m else ""


def format_value(value: float | None, kind: str) -> str:
    """A normalised value for people: 4.55e8 → "455 million", 41.2 (percent) → "41.2%"."""
    if value is None:
        return ""
    unit = {"percent": "%", "bps": " bps"}.get(kind, "")
    for scale, word in ((1e12, " trillion"), (1e9, " billion"), (1e6, " million")):
        if kind in ("currency", "count") and abs(value) >= scale:
            return f"{value / scale:,.6g}{word}"
    return f"{value:,.6g}{unit}"


def numeric_rows(checks: Sequence[NumericCheck]) -> list[dict[str, str]]:
    """The numeric check table: one row per quantity in the claim, with the evidence value
    it was compared to (normalised) and the evidence sentence it came from."""
    return [
        {
            "claim value": c.claim_text,
            "kind": c.kind,
            "status": c.status.value,
            "evidence value": format_value(c.evidence_value, c.kind),
            "evidence": c.evidence_text or "",
        }
        for c in checks
    ]
