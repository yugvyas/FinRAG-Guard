"""Signal A, the numeric verifier: the domain-specific core of the checker.

It finds every quantity in a claim (currency with a scale, percentages, basis points, per-share
amounts, counts), normalises it to base units and looks for it in the context:

- ``match``: the context states the same value (within the claim's rounding precision or a
  relative tolerance) in a related place;
- ``mismatch``: the context has the same kind of quantity, for the same thing and period, with a
  different value, or the value only appears for another fiscal year (a period mismatch);
- ``absent``: neither.

It also flags a direction mismatch: "increased" in the claim where the matching evidence says
"decreased" (or shows a negative change).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from finrag.schemas import ContextSentence, NumericCheck, NumericReport, NumericStatus
from finrag.text import STOPWORDS, expand_abbreviations, stem, tokenize

# --------------------------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------------------------

# One number with its optional currency sign, accounting parentheses and unit/scale suffix.
#   (1,234)  $(1,234)  -5%  (5.2)%  $1.2 billion  $4.8B  12.3 percent  150 basis points  .5%
# The surrounding text decides later whether it is a value, a year, a date or an identifier.
_QUANTITY = re.compile(
    r"""
    (?P<open>\()?                                       # "(1,234)": accounting negative
    (?P<minus>[-\u2212\u2013](?=\s?(?:US)?\$?\s?\(?\d))?  # "-5%", or a minus/en dash
    (?:(?P<cur>US\$|\$|€|£)\s?)?
    (?P<open2>\()?                                      # "$(1,234)"
    (?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)
    (?P<close>\))?
    (?P<suffix>
        \s?%
      | \s(?:percent|per\scent)\b
      | \s(?:percentage\spoints?)\b
      | \s(?:basis\spoints?|bps|bp)\b
      | \s(?:thousand|million|billion|trillion)s?\b
      | \s?(?:mm|mn|bn|tn)\b
      | [KMB]\b                                         # "$4.8B": only right after the digits
    )?
    """,
    re.VERBOSE | re.IGNORECASE,
)

_SCALES = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mm": 1e6, "mn": 1e6,
           "billion": 1e9, "b": 1e9, "bn": 1e9, "trillion": 1e12, "tn": 1e12}  # fmt: skip

# Words after which a number is a label, not a value: "Item 7", "Note 3", "Tier 1", "S&P 500".
_IDENTIFIER_WORDS = {
    "item", "items", "note", "notes", "part", "section", "rule", "form", "exhibit", "article",
    "level", "tier", "schedule", "chapter", "phase", "page", "no", "number", "topic", "asc",
    "asu", "footnote", "figure", "table", "step", "series", "class", "s&p", "russell", "region",
}  # fmt: skip
_MONTHS = {
    "jan", "january", "feb", "february", "mar", "march", "apr", "april", "may", "jun", "june",
    "jul", "july", "aug", "august", "sep", "sept", "september", "oct", "october", "nov",
    "november", "dec", "december",
}  # fmt: skip
_PREV_WORD = re.compile(r"([A-Za-z&]+)\.?\s*$")
# "per share", "per diluted share", "a share", "per common share" right after the number.
_PER_SHARE_AFTER = re.compile(
    r"^\s*(?:per|a)\s+(?:(?:basic|diluted|common|ordinary)\s+)*share\b", re.IGNORECASE
)
_PER_SHARE_LABEL = re.compile(r"\bper[\s-](?:\w+\s)?share\b|\beps\b", re.IGNORECASE)

# A year mention: "2024", or "FY24" / "FY 2024" / "FY'24".
_YEAR = re.compile(r"\b(?:FY\s?'?(?P<fy>\d{2}|\d{4})|(?P<y>(?:19|20)\d{2}))\b", re.IGNORECASE)
# A year stated right after a quantity: "41.2% in fiscal 2024", "$455 million for 2023".
_YEAR_AFTER = re.compile(
    r"""^[\s,]*(?:(?:in|for|during|of|as\sof)\s+)?(?:the\s+)?
        (?:(?:fiscal|calendar)\s+(?:year\s+)?|year\s+|fy\s?'?)?
        (?P<y>(?:19|20)\d{2})\b""",
    re.VERBOSE | re.IGNORECASE,
)
# Words right before a number that make it the prior period's: "to $455 million from $512
# million", "compared with $4.4 billion", "versus 39.8%".
_PRIOR = re.compile(r"\b(?:from|compared\s+(?:to|with)|versus|vs\.?)\s*$", re.IGNORECASE)
# The same words right before a year mention make it the comparison year: "compared to fiscal
# 2024", "from the fiscal year 2023", "versus 2023". Optional "the", "fiscal" and "year" may sit
# between the word and the year. Such a year never dates the sentence's other figures.
_PRIOR_YEAR = re.compile(
    r"\b(?:from|compared\s+(?:to|with)|versus|vs\.?)\s+(?:the\s+)?(?:fiscal\s+)?(?:year\s+)?$",
    re.IGNORECASE,
)
# A rendered table cell's column label: "1,707 (2024)" or "6.08 (September 28, 2024)".
# A unit word may sit in between: "11.9 years (December 31, 2023)".
_COLUMN_AFTER = re.compile(r"^\s*(?:[A-Za-z]+\s+){0,2}\((?P<label>[^()]*)\)")
# A rendered table row: "Label: value (column); value (column)".
_ROW_LABEL = re.compile(r"^(?P<label>[^:;]{1,160}):\s+(?=[-\u2212\u2013$(\d.])")

# Direction words, by stem. Stemming maps rose→ris, grew→grow, fell→fall.
_UP = {stem(w) for w in ("increase", "increased", "increases", "increasing", "rose", "rise",
                         "rises", "grew", "grow", "grows", "growth", "up", "higher", "gain",
                         "gained", "improved", "improve", "expanded", "climbed", "jumped",
                         "surged")}  # fmt: skip
_DOWN = {stem(w) for w in ("decrease", "decreased", "decreases", "decreasing", "declined",
                           "decline", "declines", "fell", "fall", "falls", "dropped", "drop",
                           "down", "lower", "reduced", "reduction", "contracted", "shrank",
                           "dipped", "slipped")}  # fmt: skip
# Words that say nothing about *what* a number measures.
_CONTEXT_STOP = {"approximately", "about", "around", "roughly", "nearly", "compared", "million",
                 "billion", "thousand", "trillion", "percent", "percentage", "fiscal", "year",
                 "fy", "basis", "points", "bps", "per", "share", "to", "from", "of", "was",
                 "were", "by", "total", "during", "versus", "primarily", "mainly", "due",
                 "driven", "respectively", "ended", "end", "approximate"}  # fmt: skip
_CONTEXT_STOP = {stem(w) for w in _CONTEXT_STOP} | _UP | _DOWN

_WINDOW_BEFORE = 8  # content tokens of context taken before a quantity
_WINDOW_AFTER = 4


@dataclass(frozen=True)
class Quantity:
    text: str  # as written, e.g. "$1.2 billion"
    kind: str  # currency | percent | bps | per_share | count
    raw: float  # the printed number, signed: -1234.0 for "(1,234)"
    scale: float  # multiplier from a scale word or table caption; 1.0 when there is none
    scale_known: bool  # False for a bare number with no caption: its scale is unknown
    from_caption: bool  # the scale came from a table caption, not from the text itself
    half_unit: float  # half a unit of the last printed digit, in printed units (0.05 for 1.2)
    year: int | None  # the fiscal year it belongs to, when stated or implied
    direction: int  # +1 / -1 from a nearby direction word or a negative change, else 0
    context: frozenset[str]  # stemmed content words around it (or its table row's label)
    start: int = 0

    @property
    def value(self) -> float:
        """In base units: 1.2e9 for "$1.2 billion", 12.3 for "12.3%"."""
        return self.raw * self.scale


def _year_of(m: re.Match[str]) -> int:
    if m.group("y"):
        return int(m.group("y"))
    fy = m.group("fy")
    return int(fy) if len(fy) == 4 else 2000 + int(fy)


def _is_year(m: re.Match[str]) -> bool:
    num = m.group("num")
    return (
        not m.group("cur")
        and not m.group("suffix")
        and not m.group("minus")
        and num.isdigit()
        and len(num) == 4
        and 1900 <= int(num) <= 2100
    )


def _skip(text: str, m: re.Match[str]) -> bool:
    """True if the number is part of an identifier, a date or a footnote marker."""
    start, end = m.start(), m.end()
    before = text[:start]
    after = text[end:]
    if before and (before[-1].isalnum() or before[-1] in "_/"):
        return True  # "COVID-19" (the "-" was read as a minus), "Q3", "10b5-1"
    if re.match(r"^-?[A-Za-z]", after) and not m.group("suffix"):
        return True  # "10-K", "1A", "3rd"
    if re.match(r"^[.,]\d", after):
        return True  # "1.2.3" version numbers, "1,2" lists
    prev = _PREV_WORD.search(before)
    if prev:
        word = prev.group(1).lower()
        if word in _IDENTIFIER_WORDS and not m.group("cur"):
            return True
        if word in _MONTHS and m.group("num").isdigit() and int(m.group("num")) <= 31:
            return True  # the day in "September 30, 2024"
    # "(1)" after a word is a footnote marker; in a table cell ("| (5)", ": (5)") it's a value.
    return bool(
        m.group("open")
        and m.group("close")
        and not m.group("cur")
        and not m.group("suffix")
        and m.group("num").isdigit()
        and len(m.group("num")) == 1
        and not re.search(r"(?:\||:|;)\s*$", before)
    )


def _kind_and_scale(m: re.Match[str], after: str, label: str) -> tuple[str, float | None]:
    """The quantity's kind and its explicit scale (None when no scale word says it)."""
    suffix = (m.group("suffix") or "").strip().lower()
    if suffix.startswith(("%", "percent", "per cent", "percentage")):
        return "percent", 1.0
    if suffix.startswith(("basis", "bp")):
        return "bps", 1.0
    scale = None
    word = suffix.rstrip("s")
    if word in _SCALES and (len(word) > 1 or m.group("cur")):
        scale = _SCALES[word]
    if scale is None and (_PER_SHARE_AFTER.match(after) or _PER_SHARE_LABEL.search(label)):
        return "per_share", 1.0
    return ("currency" if m.group("cur") else "count"), scale


def _context(tokens: list[tuple[int, str]], start: int, end: int) -> frozenset[str]:
    before = [t for pos, t in tokens if pos < start]
    after = [t for pos, t in tokens if pos >= end]
    return frozenset(before[-_WINDOW_BEFORE:] + after[:_WINDOW_AFTER])


def _direction(raw_tokens: list[tuple[int, str]], start: int, end: int) -> int:
    """The nearest direction word: up to 6 tokens before the quantity, else 2 after."""
    before = [t for pos, t in raw_tokens if pos < start][-6:]
    after = [t for pos, t in raw_tokens if pos >= end][:2]
    for tok in [*reversed(before), *after]:
        if tok in _UP:
            return 1
        if tok in _DOWN:
            return -1
    return 0


def _clause_tokens(clause: str, offset: int) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """(content tokens, all stemmed tokens) of a clause, each with its position in the text."""
    content: list[tuple[int, str]] = []
    every: list[tuple[int, str]] = []
    for w in re.finditer(r"[A-Za-z][A-Za-z&'\-]*", clause):
        for tok in tokenize(w.group(0), stem_words=True):
            every.append((offset + w.start(), tok))
            word = w.group(0).lower().removesuffix("'s")
            if tok not in _CONTEXT_STOP and len(tok) > 1 and word not in STOPWORDS:
                content.append((offset + w.start(), tok))
    return content, every


@lru_cache(maxsize=50_000)
def extract_quantities(
    text: str, caption_scale: float | None = None, default_year: int | None = None
) -> tuple[Quantity, ...]:
    """Every value-like number in ``text``. Years, dates, Item/Note numbers and footnote
    markers are skipped. ``caption_scale`` (1e6 for a table "in millions") scales bare amounts;
    ``default_year`` is the year of a quantity that no year mention claims."""
    row = _ROW_LABEL.match(text)
    label = row.group("label") if row else ""
    out: list[dict[str, object]] = []
    years: list[tuple[int, int, int]] = []  # (start, end, year) of year mentions
    for ym in _YEAR.finditer(text):
        years.append((ym.start(), ym.end(), _year_of(ym)))

    # Context comes from the row label for a rendered table row, else from the clause.
    clauses = [(0, len(text))]
    if not row:
        clauses = []
        pos = 0
        for part in re.split(r"(;)", text):
            if part != ";":
                clauses.append((pos, pos + len(part)))
            pos += len(part)
    label_content, label_every = _clause_tokens(label, 0) if row else ([], [])

    claimed_years: set[int] = set()  # indexes into `years` attached to a quantity
    for m in _QUANTITY.finditer(text):
        if _is_year(m) or _skip(text, m):
            continue
        if row and m.start() < len(label):
            continue  # a number inside the label, e.g. "Notes due 2029 | ..."
        after = text[m.end() :]
        kind, scale = _kind_and_scale(m, after, label or text[max(0, m.start() - 60) : m.start()])
        num = m.group("num")
        raw = float(num.replace(",", ""))
        minus = m.group("minus") and (m.start() == 0 or text[m.start() - 1] in " \t(|:;$")
        parens = (m.group("open") or m.group("open2")) and m.group("close")
        if minus or parens:
            raw = -raw
        decimals = len(num.split(".")[1]) if "." in num else 0
        scale_known = scale is not None or kind in ("percent", "bps", "per_share")
        from_caption = False
        if scale is None and kind in ("currency", "count") and caption_scale:
            scale, scale_known, from_caption = caption_scale, True, True
        # Year: a column label right after it, or "in fiscal 2024" right after it.
        year = None
        col = _COLUMN_AFTER.match(after)
        if col:
            ys = {_year_of(y) for y in _YEAR.finditer(col.group("label"))}
            year = ys.pop() if len(ys) == 1 else None
            if year is not None:
                claimed_years.update(
                    i
                    for i, (s, _, _) in enumerate(years)
                    if m.end() <= s <= m.end() + len(col.group(0))
                )
        else:
            ya = _YEAR_AFTER.match(after)
            if ya:
                year = int(ya.group("y"))
                at = m.end() + ya.start("y")
                claimed_years.update(i for i, (s, e, _) in enumerate(years) if s <= at < e)
        if row:
            content, every = label_content, label_every
            ctx = frozenset(t for _, t in content)
            direction = 0
        else:
            c0, c1 = next((a, b) for a, b in clauses if a <= m.start() <= b)
            content, every = _clause_tokens(text[c0:c1], c0)
            ctx = _context(content, m.start(), m.end())
            direction = _direction(every, m.start(), m.end())
        if direction == 0 and raw < 0 and kind in ("percent", "bps"):
            direction = -1  # "(5.2)%" in a change column
        out.append(
            dict(text=m.group(0).strip(), kind=kind, raw=raw, scale=scale or 1.0,
                 scale_known=scale_known, from_caption=from_caption,
                 half_unit=0.5 * 10**-decimals, year=year, direction=direction, context=ctx,
                 start=m.start())
        )  # fmt: skip

    # Years no quantity claimed: if exactly one, it dates the quantities without a year
    # ("During 2024, revenue was $4.8 billion"); otherwise fall back to the default.
    free = {
        y
        for i, (s, _, y) in enumerate(years)
        if i not in claimed_years and s >= len(label) and not _PRIOR_YEAR.search(text[:s])
    }
    implied = free.pop() if len(free) == 1 else default_year

    def year(q: dict[str, object]) -> int | None:
        if q["year"] is not None:
            return q["year"]  # type: ignore[return-value]
        if implied is not None and _PRIOR.search(text[: q["start"]]):  # type: ignore[index]
            return implied - 1  # "decreased to $455 million from $512 million"
        return implied

    return tuple(Quantity(**{**q, "year": year(q)}) for q in out)  # type: ignore[arg-type]


def parse_caption_scale(caption: str | None) -> float | None:
    """'(In millions, except per-share amounts)' → 1e6; '$ in thousands' → 1e3; else None."""
    if not caption:
        return None
    m = re.search(r"\bin\s+(thousands|millions|billions)\b|\(\$\s?(000s|M|MM|B|bn|mn)\)", caption,
                  re.IGNORECASE)  # fmt: skip
    if not m:
        return None
    word = (m.group(1) or m.group(2)).lower()
    return {"thousands": 1e3, "000s": 1e3, "millions": 1e6, "m": 1e6, "mm": 1e6, "mn": 1e6,
            "billions": 1e9, "b": 1e9, "bn": 1e9}[word]  # fmt: skip


def years_in(text: str) -> set[int]:
    return {_year_of(m) for m in _YEAR.finditer(text)}


# --------------------------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------------------------

_AMOUNTS = {"currency", "count", "per_share"}
_MULTIPLIERS = (1.0, 1e3, 1e6, 1e9)


def _compatible(q: Quantity, e: Quantity) -> bool:
    """Kinds that can state the same value: a "$455 million" claim vs a bare "455" table cell,
    or "$3.44 per diluted share" vs a "Diluted | $ 3.44" row."""
    if q.kind in _AMOUNTS and e.kind in _AMOUNTS:
        return True
    return q.kind == e.kind


def _rival_kind(q: Quantity, e: Quantity) -> bool:
    """Stricter than _compatible: only these make a different value a contradiction."""
    if q.kind == "per_share" or e.kind == "per_share":
        return q.kind == e.kind
    return _compatible(q, e)


def _readings(x: Quantity, other: Quantity) -> list[tuple[float, float]]:
    """The base-unit values ``x`` may stand for, each with its rounding half-unit."""
    if not x.scale_known:
        return [(x.raw * k, x.half_unit * k) for k in _MULTIPLIERS]
    out = [(x.value, x.half_unit * x.scale)]
    if x.from_caption and other.kind == "per_share":
        out.append((x.raw, x.half_unit))  # "in millions, except per-share amounts"
    return out


# A claim figure printed with this many significant digits is an exact copy ("97,690",
# "$85.84 billion"), not a rounding, so it gets no relative tolerance: 97,690 is not 2023's
# 96,773 even though the two are within 2%. Rounded figures ("$96.8 billion", "166,000") keep it.
_EXACT_DIGITS = 4


def close(q: Quantity, e: Quantity, rel_tol: float) -> bool:
    """Same value within the stated rounding of either number, or ``rel_tol`` of the claim's
    when the claim is rounded (fewer than ``_EXACT_DIGITS`` significant digits).

    "$1.2 billion" (half unit 0.05 billion) matches anything from 1.15 to 1.25 billion. When one
    side's scale is unknown (a bare number with no caption), each common scale is tried; when
    both are unknown the printed numbers are compared.
    """
    if significant_digits(q) >= _EXACT_DIGITS:
        rel_tol = 0.0

    def within(a: float, a_half: float, b: float, b_half: float) -> bool:
        tol = max(a_half, b_half, rel_tol * abs(a))
        return abs(abs(a) - abs(b)) <= tol + 1e-9 * max(abs(a), abs(b), 1.0)

    if not q.scale_known and not e.scale_known:
        return within(q.raw, q.half_unit, e.raw, e.half_unit)
    return any(within(a, ah, b, bh) for a, ah in _readings(q, e) for b, bh in _readings(e, q))


def overlap(q: Quantity, e: Quantity) -> float:
    """Share of the claim quantity's context words found around the evidence quantity."""
    if not q.context:
        return 1.0
    return len(q.context & e.context) / len(q.context)


def _same_period(q: Quantity, e: Quantity) -> bool:
    return q.year is None or e.year is None or q.year == e.year


def _fmt(x: float) -> str:
    if x == 0 or abs(x) >= 1000 or x != round(x, 2):
        return f"{x:,.6g}"
    return f"{x:g}"


def _describe(e: Quantity, s: ContextSentence) -> str:
    text = s.text if len(s.text) <= 160 else s.text[:157] + "..."
    return f"[{s.source_index}] {text}"


_MATCH_OVERLAP = 0.34  # a value counts as found only in a related place
_DISTINCTIVE_DIGITS = 3  # an exact copy of 85.8 or 24,875 is unlikely to be a coincidence


def significant_digits(q: Quantity) -> int:
    """Digits that carry information as printed: 3 for "$85.8", "297", "0.455"; 1 for "1,000";
    2 for "23%". Trailing zeros of a whole number are rounding, not information."""
    decimals = max(0, round(-math.log10(2 * q.half_unit)))
    digits = f"{abs(q.raw):.{decimals}f}".replace(".", "").lstrip("0")
    return len(digits if decimals else digits.rstrip("0"))


_RIVAL_OVERLAP = 0.5  # a different value contradicts only when the context clearly agrees


def verify(
    claim: str,
    context: Sequence[ContextSentence],
    *,
    rel_tol: float = 0.02,
    ignore: frozenset[str] = frozenset(),
) -> NumericReport:
    """Check every quantity of ``claim`` against the context sentences.

    ``ignore`` holds stemmed words that say who, not what (the companies' names): they are
    dropped from the claim's context so "Bluefin's fuel expense" can match a "Fuel" row.
    """
    quantities = [
        q if not ignore else _replace_context(q, q.context - ignore)
        for q in extract_quantities(expand_abbreviations(claim))
    ]
    evidence = [(s, e) for s in context for e in extract_quantities(s.text, s.scale, s.fiscal_year)]
    report = NumericReport()
    for q in quantities:
        _check_one(q, evidence, rel_tol, report)
    return report


def _replace_context(q: Quantity, context: frozenset[str]) -> Quantity:
    from dataclasses import replace

    return replace(q, context=context)


def _check_one(
    q: Quantity,
    evidence: Iterable[tuple[ContextSentence, Quantity]],
    rel_tol: float,
    report: NumericReport,
) -> None:
    related = [(s, e, overlap(q, e)) for s, e in evidence if _compatible(q, e)]
    matches = [(s, e, o) for s, e, o in related if o >= _MATCH_OVERLAP and close(q, e, rel_tol)]
    in_period = [x for x in matches if _same_period(q, x[1])]

    def check(status: NumericStatus, hit: tuple[ContextSentence, Quantity, float] | None) -> None:
        report.checks.append(
            NumericCheck(
                claim_text=q.text,
                kind=q.kind,
                value=q.value,
                status=status,
                evidence_text=hit[0].text if hit else None,
                evidence_value=hit[1].value if hit else None,
            )
        )

    if in_period:
        best = max(in_period, key=lambda x: (x[2], x[1].year == q.year))
        check(NumericStatus.MATCH, best)
        directed = [x for x in in_period if x[1].direction]
        if q.direction and directed and all(x[1].direction == -q.direction for x in directed):
            report.direction_mismatch = True
            word = "an increase" if q.direction > 0 else "a decrease"
            report.reasons.append(
                f"direction: the claim makes {q.text} {word}, the evidence the opposite: "
                f"{_describe(directed[0][1], directed[0][0])}"
            )
        return
    rivals = [
        (s, e, o)
        for s, e, o in related
        if q.context and o >= _RIVAL_OVERLAP and _rival_kind(q, e) and _same_period(q, e)
    ]
    # A period swap copies another year's figure as printed (within its rounding). A value only
    # within ``rel_tol`` of another year's is a wrong number when its own year has a figure:
    # 95,231 for 2022 next to 95,341 (2024) and 78,453 (2022) is a number change, not a swap.
    exact = [x for x in matches if close(q, x[1], 0.0)]
    if exact or (matches and not rivals):
        best = max(exact or matches, key=lambda x: x[2])
        check(NumericStatus.MISMATCH, best)
        report.period_mismatch = True
        if exact:
            said = f"is the {best[1].year} figure, not {q.year}"
        else:
            said = f"is close to the {best[1].year} figure ({_fmt(best[1].raw)}), not {q.year}'s"
        report.reasons.append(f"period: {q.text} {said}: {_describe(best[1], best[0])}")
        return
    if rivals:
        best = max(rivals, key=lambda x: (x[2], x[1].year == q.year))
        check(NumericStatus.MISMATCH, best)
        report.reasons.append(
            f"number: the claim says {q.text}, the evidence {_fmt(best[1].raw)}"
            f"{' (scaled ' + _fmt(best[1].value) + ')' if best[1].scale != 1 else ''}: "
            f"{_describe(best[1], best[0])}"
        )
        return
    # A distinctive figure copied exactly, in its own period, from a sentence that shares some
    # wording is found even below the usual overlap: real answers say "buybacks" where the
    # filing says "repurchased ... common stock". Nothing above contradicted it, and an entity
    # swap ("Salaries" for "Fuel") shares no words with the row it copied, so stays absent.
    copied = [x for x in related if x[2] > 0 and _same_period(q, x[1]) and close(q, x[1], 0.0)]
    if copied and significant_digits(q) >= _DISTINCTIVE_DIGITS:
        check(NumericStatus.MATCH, max(copied, key=lambda x: x[2]))
        return
    check(NumericStatus.ABSENT, None)
    report.reasons.append(f"number: {q.text} is not in the sources")
