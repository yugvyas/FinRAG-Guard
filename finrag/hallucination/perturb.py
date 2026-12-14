"""Controlled corruptions of filing text: the benchmark's negatives and the UI's live demo.

Each function takes a sentence and returns it with one fact made wrong, or None when that kind
of error can't be made from it. ``inject`` applies one to a cited answer, keeping its ``[n]``
markers, so the checker can be shown catching it.
"""

from __future__ import annotations

import random
import re

from finrag.hallucination.numeric import extract_quantities
from finrag.schemas import Injection
from finrag.text import extract_citations, split_sentences

# A printed number: "1,245", "8.2", "13". Years are filtered out by the callers that care.
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
# A four-digit year from 1900 to 2099, as a whole word.
YEAR = re.compile(r"\b((?:19|20)\d{2})\b")


def format_like(value: float, template: str) -> str:
    """Print ``value`` with the template number's decimals and thousands separators."""
    decimals = len(template.split(".")[1]) if "." in template else 0
    return f"{value:,.{decimals}f}" if "," in template else f"{value:.{decimals}f}"


def differs(a: str, b: str) -> bool:
    """Two printed values that differ by more than 5% (so swapping them is a real error)."""
    try:
        x = float(re.sub(r"[^\d.]", "", a))
        y = float(re.sub(r"[^\d.]", "", b))
    except ValueError:
        return False
    return abs(x - y) > 0.05 * max(abs(x), abs(y), 1e-9)


def change_number(text: str, rng: random.Random) -> str | None:
    """One value moved by 5-40% up or down, printed in the same format."""
    quantities = [q for q in extract_quantities(text) if abs(q.raw) >= 1]
    if not quantities:
        return None
    q = rng.choice(quantities)
    m = NUMBER.search(text, q.start)
    if not m:
        return None
    old = m.group(0)
    for _ in range(10):
        factor = 1 + rng.choice([-1, 1]) * rng.uniform(0.05, 0.40)
        new = format_like(abs(q.raw) * factor, old)
        if differs(old, new) and new not in text:
            return text[: m.start()] + new + text[m.end() :]
    return None


_SCALES = {"million": "billion", "billion": "million", "thousand": "million"}


def swap_scale(text: str) -> str | None:
    """million ↔ billion (thousand → million), or "$4.8B" ↔ "$4.8M"."""
    m = re.search(r"\b(million|billion|thousand)\b", text, re.IGNORECASE)
    if m:
        word = m.group(1)
        new = _SCALES[word.lower()]
        new = new.capitalize() if word[0].isupper() else new
        return text[: m.start()] + new + text[m.end() :]
    # "$4.8B": a currency amount with a one-letter M/B scale suffix.
    m = re.search(r"(\$\s?\d[\d,.]*)([MB])\b", text)
    if m:
        return text[: m.start(2)] + ("B" if m.group(2) == "M" else "M") + text[m.end(2) :]
    return None


def swap_period(text: str) -> str | None:
    """With two or more years, swap the two latest (each figure gets the other's year);
    with one, move it back a year. Needs a value for the year to date."""
    years = sorted({int(y) for y in YEAR.findall(text)})
    if not years or not extract_quantities(text):
        return None
    if len(years) >= 2:
        a, b = years[-1], years[-2]
        return re.sub(rf"\b({a}|{b})\b", lambda m: str(b if m.group(1) == str(a) else a), text)
    return re.sub(rf"\b{years[-1]}\b", str(years[-1] - 1), text)


FLIPS = {
    "increased": "decreased", "decreased": "increased", "increase": "decrease",
    "decrease": "increase", "increases": "decreases", "decreases": "increases",
    "increasing": "decreasing", "decreasing": "increasing", "rose": "fell", "fell": "rose",
    "grew": "declined", "declined": "grew", "higher": "lower", "lower": "higher",
    "improved": "worsened", "favorable": "unfavorable", "unfavorable": "favorable",
}  # fmt: skip
# Direction words, plus "up"/"down" only where they state a change: "up 3%", "down 40 basis
# points", "up by $2 million" (not "set up 3 branches").
_FLIP = re.compile(
    r"\b(" + "|".join(FLIPS) + r")\b"
    r"|\b(up|down)(?=\s+(?:by\b|\d[\d,.]*\s*(?:%|percent\b|basis points?\b|bps\b)))",
    re.I,
)


def flip_direction(text: str) -> str | None:
    """Every direction word reversed: increased → decreased, up 3% → down 3%."""

    def flip(m: re.Match[str]) -> str:
        word = m.group(0)
        new = FLIPS.get(word.lower()) or {"up": "down", "down": "up"}[word.lower()]
        return new.capitalize() if word[0].isupper() else new

    out = _FLIP.sub(flip, text)
    return out if out != text else None


INJECTIONS = ("number_change", "scale_swap", "period_swap", "direction_flip")


def _apply(kind: str, text: str, rng: random.Random) -> str | None:
    if kind == "number_change":
        return change_number(text, rng)
    if kind == "scale_swap":
        return swap_scale(text)
    if kind == "period_swap":
        return swap_period(text)
    if kind == "direction_flip":
        return flip_direction(text)
    raise ValueError(f"unknown injection {kind!r}; choose from {', '.join(INJECTIONS)}")


def inject(answer: str, *, kind: str | None = None, seed: int | None = None) -> Injection | None:
    """Make one fact in ``answer`` wrong: a random sentence that states a number, a random
    kind of error that applies to it (or ``kind``). None when nothing in it can be corrupted.
    The sentence keeps its ``[n]`` markers, so it still cites the source that disproves it."""
    rng = random.Random(seed)
    sentences = split_sentences(answer)
    order = list(range(len(sentences)))
    rng.shuffle(order)
    kinds = [kind] if kind else list(INJECTIONS)
    for i in order:
        text, cited = extract_citations(sentences[i])
        if not NUMBER.search(text):
            continue
        for k in rng.sample(kinds, len(kinds)):
            out = _apply(k, text, rng)
            if not out or out == text:
                continue
            body, end = (out[:-1], out[-1]) if out[-1] in ".!?" else (out, ".")
            marks = "".join(f"[{n}]" for n in cited)
            corrupted = f"{body} {marks}{end}" if marks else f"{body}{end}"
            new = [*sentences[:i], corrupted, *sentences[i + 1 :]]
            return Injection(
                kind=k,
                sentence=i,
                original=sentences[i],
                corrupted=corrupted,
                answer=" ".join(new),
            )
    return None
