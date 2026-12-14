"""Build the checker benchmark from the corpus itself: real sentences, corrupted on purpose.

About 500 sentences and table rows that state a number are sampled, stratified by company and
Item. Each one gives:

- positives (label ``supported``): the sentence as written, and a light paraphrase when a
  template fits (synonyms for prose; a table row restated as one sentence);
- two negatives (label ``hallucinated``) of different perturbation types, picked so every
  type is used about equally often wherever it applies:

  number_change   391,035 → 412,880 (±5-40%)       scale_swap      million → billion
  period_swap     fiscal 2024 → fiscal 2023         entity_swap     Fuel → Salaries (same table)
  direction_flip  increased → decreased             fabrication     a plausible made-up sentence
  wrong_citation  the right sentence citing a chunk that doesn't contain it

Each item keeps its context: the source chunk plus the chunks hybrid retrieval returns for the
sentence (same company), in [n] order. Companies are split 30/70 into dev and test, so the risk
calibration never sees the test companies. Everything is seeded: the same index gives the same
file.

    python eval/build_benchmark.py            # → eval/benchmark.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from finrag.config import get_settings
from finrag.hallucination.evidence import context_sentences
from finrag.hallucination.numeric import extract_quantities
from finrag.ingest.loader import read_chunks_jsonl
from finrag.retrieval.index import HybridIndex
from finrag.retrieval.router import company_aliases
from finrag.schemas import BenchmarkItem, Chunk, ContextSentence

log = logging.getLogger("build_benchmark")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "benchmark.jsonl"
SEED = 13
PER_COMPANY = 50
DEV_SHARE = 0.3  # of the companies: the 30/70 split (3 of 10)
CONTEXT_K = 6
NEGATIVE_TYPES = (
    "number_change",
    "scale_swap",
    "period_swap",
    "entity_swap",
    "direction_flip",
    "fabrication",
    "wrong_citation",
)
_SKIP_SECTIONS = {"15", "16", "full"}  # exhibit lists and the form summary


@dataclass
class Source:
    sentence: ContextSentence
    chunk: Chunk
    rows: list[str]  # for a table: every rendered row of its chunk (entity swaps use them)


# --------------------------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------------------------


def _usable(s: ContextSentence) -> bool:
    if not 40 <= len(s.text) <= 320:
        return False
    if not s.is_table and not re.match(r"^[A-Z\"'(]", s.text):
        return False  # a fragment
    qs = [q for q in extract_quantities(s.text, s.scale, s.fiscal_year) if abs(q.raw) >= 1]
    if not 1 <= len(qs) <= 6:
        return False
    if s.is_table:
        return any(q.year for q in qs)  # a row whose columns carry years
    return True


def candidates(chunks: Sequence[Chunk]) -> dict[str, dict[str, list[Source]]]:
    """ticker → section → usable sentences."""
    out: dict[str, dict[str, list[Source]]] = defaultdict(lambda: defaultdict(list))
    for chunk in chunks:
        if chunk.section in _SKIP_SECTIONS:
            continue
        sentences = context_sentences([chunk])
        rows = [s.text for s in sentences] if chunk.is_table else []
        for s in sentences:
            if _usable(s):
                out[chunk.ticker][chunk.section].append(Source(s, chunk, rows))
    return out


def allocate(counts: dict[str, int], n: int) -> dict[str, int]:
    """Split ``n`` across groups in proportion to their size (largest remainder), at least one
    per non-empty group while ``n`` allows, never more than a group holds."""
    total = sum(counts.values())
    if total <= n:
        return dict(counts)
    share = {g: n * c / total for g, c in counts.items()}
    alloc = {g: min(counts[g], max(1, int(share[g]))) for g in counts}
    while sum(alloc.values()) > n:  # the minimum of one overshot: take from the largest
        g = max(alloc, key=lambda x: (alloc[x], x))
        alloc[g] -= 1
    order = sorted(counts, key=lambda g: (-(share[g] - int(share[g])), g))
    i = 0
    while sum(alloc.values()) < n and i < 10 * len(order):
        g = order[i % len(order)]
        if alloc[g] < counts[g]:
            alloc[g] += 1
        i += 1
    return alloc


def sample(pool: dict[str, dict[str, list[Source]]], per_company: int, rng: random.Random):  # type: ignore[no-untyped-def]
    picked: list[Source] = []
    for ticker in sorted(pool):
        sections = pool[ticker]
        alloc = allocate({sec: len(v) for sec, v in sections.items()}, per_company)
        for sec in sorted(alloc):
            picked.extend(rng.sample(sections[sec], alloc[sec]))
    return picked


# --------------------------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------------------------

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _format_like(value: float, template: str) -> str:
    """Print ``value`` with the template number's decimals and thousands separators."""
    decimals = len(template.split(".")[1]) if "." in template else 0
    text = f"{value:,.{decimals}f}" if "," in template else f"{value:.{decimals}f}"
    return text


def _short_name(chunk: Chunk) -> str:
    aliases = company_aliases(chunk.company)
    name = aliases[-1] if aliases else chunk.ticker
    return " ".join(w.upper() if len(w) <= 3 else w.capitalize() for w in name.split())


def _numbers_of(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM.findall(text) if not re.fullmatch(r"(19|20)\d\d", n)}


def _row_cells(row: str) -> tuple[str, list[tuple[str, str]]]:
    """'Fuel: 455 (2024); 512 (2023)' → ('Fuel', [('455', '2024'), ('512', '2023')])."""
    label, _, rest = row.partition(": ")
    cells = []
    for part in rest.split("; "):
        m = re.match(r"^(.*?)\s*\(([^()]*)\)$", part.strip())
        cells.append((m.group(1), m.group(2)) if m else (part.strip(), ""))
    return label, cells


def _year(label: str) -> str | None:
    years = re.findall(r"(?:19|20)\d{2}", label)
    return years[0] if len(set(years)) == 1 else None


def _differs(a: str, b: str) -> bool:
    """Two printed values that differ by more than 5% (so the swap is a real error)."""
    try:
        x = float(re.sub(r"[^\d.]", "", a))
        y = float(re.sub(r"[^\d.]", "", b))
    except ValueError:
        return False
    return abs(x - y) > 0.05 * max(abs(x), abs(y), 1e-9)


# --------------------------------------------------------------------------------------------
# Positives
# --------------------------------------------------------------------------------------------

_PARAPHRASES = [
    (r"\bincreased\b", "rose"),
    (r"\bdecreased\b", "fell"),
    (r"\bapproximately\b", "about"),
    (r"\bprimarily\b", "mainly"),
    (r"\bcompared (?:with|to)\b", "versus"),
    (r"\bdue to\b", "because of"),
    (r"^As of\b", "At"),
    (r"\bwas(?=\s+\$?\d)", "totaled"),  # "was $4.8 billion", not "was reduced"
]


def paraphrase(src: Source) -> str | None:
    s = src.sentence
    if s.is_table:
        label, cells = _row_cells(s.text)
        if re.search(r"\d", label):
            return None  # "April 2022 Notes issuance of $12.8 billion" doesn't restate well
        for value, column in cells:
            year = _year(column)
            if not year or not _NUM.search(value):
                continue
            q = extract_quantities(f"x: {value} ({column})", s.scale, s.fiscal_year)
            if not q:
                continue
            scale = ""
            if q[0].from_caption and q[0].kind in ("currency", "count"):
                scale = {1e3: " thousand", 1e6: " million", 1e9: " billion"}.get(q[0].scale, "")
            subject = label if label.isupper() else label[0].lower() + label[1:]
            return (
                f"{_short_name(src.chunk)} reported {subject} of {value}{scale} in fiscal {year}."
            )
        return None
    text = s.text
    for pattern, repl in _PARAPHRASES:
        text = re.sub(pattern, repl, text, count=1)
    return text if text != s.text else None


# --------------------------------------------------------------------------------------------
# Negatives: each returns the corrupted claim, or None when the type doesn't apply
# --------------------------------------------------------------------------------------------


def number_change(text: str, src: Source, rng: random.Random) -> str | None:
    quantities = [q for q in extract_quantities(text) if abs(q.raw) >= 1]
    if not quantities:
        return None
    q = rng.choice(quantities)
    m = _NUM.search(text, q.start)
    if not m:
        return None
    old = m.group(0)
    for _ in range(10):
        factor = 1 + rng.choice([-1, 1]) * rng.uniform(0.05, 0.40)
        new = _format_like(abs(q.raw) * factor, old)
        if _differs(old, new) and new not in text:
            return text[: m.start()] + new + text[m.end() :]
    return None


_SCALE_SWAP = {"million": "billion", "billion": "million", "thousand": "million"}


def scale_swap(text: str, src: Source, rng: random.Random) -> str | None:
    m = re.search(r"\b(million|billion|thousand)\b", text, re.IGNORECASE)
    if m:
        word = m.group(1)
        new = _SCALE_SWAP[word.lower()]
        new = new.capitalize() if word[0].isupper() else new
        return text[: m.start()] + new + text[m.end() :]
    m = re.search(r"(\$\s?\d[\d,.]*)([MB])\b", text)
    if m:
        return text[: m.start(2)] + ("B" if m.group(2) == "M" else "M") + text[m.end(2) :]
    return None


def period_swap(text: str, src: Source, rng: random.Random) -> str | None:
    if src.sentence.is_table and ": " in text and "; " in text:
        label, cells = _row_cells(text)
        dated = [(i, v, _year(c)) for i, (v, c) in enumerate(cells) if _year(c) and v]
        for (i, vi, yi), (j, vj, yj) in itertools.pairwise(dated):
            if yi != yj and _differs(vi, vj):
                cells = list(cells)
                cells[i] = (vi, cells[i][1].replace(yi, yj))
                cells[j] = (vj, cells[j][1].replace(yj, yi))
                return f"{label}: " + "; ".join(f"{v} ({c})" if c else v for v, c in cells)
        return None
    years = sorted({int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", text)})
    if not years or not extract_quantities(text):
        return None
    if len(years) >= 2:
        # Swap the two most recent years: each figure now carries the other year's label.
        a, b = years[-1], years[-2]
        return re.sub(rf"\b({a}|{b})\b", lambda m: str(b if m.group(1) == str(a) else a), text)
    return re.sub(rf"\b{years[-1]}\b", str(years[-1] - 1), text)


_METRIC_SWAPS = [
    ("net income", "operating income"),
    ("operating income", "net income"),
    ("gross margin", "operating margin"),
    ("operating margin", "gross margin"),
    ("net sales", "operating expenses"),
    ("total revenues", "total expenses"),
    ("revenues", "operating expenses"),
    ("revenue", "operating expenses"),
    ("cost of sales", "net sales"),
    ("research and development", "selling, general and administrative"),
    ("capital expenditures", "dividends paid"),
    ("cash and cash equivalents", "long-term debt"),
    ("employees", "customers"),
    ("diluted", "basic"),
]


def entity_swap(text: str, src: Source, rng: random.Random) -> str | None:
    if src.sentence.is_table and ": " in text:
        label, cells = _row_cells(text)
        others = []
        for row in src.rows:
            other, other_cells = _row_cells(row)
            if other == label or not other_cells or not cells:
                continue
            if all(_differs(a[0], b[0]) for a, b in zip(cells, other_cells, strict=False)):
                others.append(other)
        if not others:
            return None
        return rng.choice(others) + text[len(label) :]
    for old, new in _METRIC_SWAPS:
        m = re.search(rf"\b{re.escape(old)}\b", text, re.IGNORECASE)
        if m:
            repl = new.capitalize() if m.group(0)[0].isupper() else new
            return text[: m.start()] + repl + text[m.end() :]
    return None


_FLIPS = {
    "increased": "decreased", "decreased": "increased", "increase": "decrease",
    "decrease": "increase", "increases": "decreases", "decreases": "increases",
    "increasing": "decreasing", "decreasing": "increasing", "rose": "fell", "fell": "rose",
    "grew": "declined", "declined": "grew", "higher": "lower", "lower": "higher",
    "improved": "worsened", "favorable": "unfavorable", "unfavorable": "favorable",
}  # fmt: skip
# Direction words, plus "up"/"down" only where they state a change: "up 3%", "down 40 basis
# points", "up by $2 million" (not "set up 3 branches").
_FLIP = re.compile(
    r"\b(" + "|".join(_FLIPS) + r")\b"
    r"|\b(up|down)(?=\s+(?:by\b|\d[\d,.]*\s*(?:%|percent\b|basis points?\b|bps\b)))",
    re.I,
)


def direction_flip(text: str, src: Source, rng: random.Random) -> str | None:
    if src.sentence.is_table:
        return None

    def flip(m: re.Match[str]) -> str:
        word = m.group(0)
        new = _FLIPS.get(word.lower()) or {"up": "down", "down": "up"}[word.lower()]
        return new.capitalize() if word[0].isupper() else new

    out = _FLIP.sub(flip, text)
    return out if out != text else None


_FABRICATED = [
    "{name} reported advertising expense of ${v:,} million in fiscal {y}.",
    "{name}'s customer acquisition costs rose {p}% in fiscal {y}.",
    "{name} spent ${v:,} million on carbon offset purchases in fiscal {y}.",
    "{name} returned ${v:,} million to shareholders through a special dividend in fiscal {y}.",
    "{name}'s average revenue per user was ${small} in fiscal {y}.",
    "{name} recorded royalty income of ${v:,} million in fiscal {y}.",
    "{name}'s warranty claims declined {p}% in fiscal {y}.",
    "{name} opened {count:,} new offices in fiscal {y}.",
    "{name} paid ${v:,} million in litigation settlements to former distributors in fiscal {y}.",
    "{name}'s employee training spending increased {p}% to ${v:,} million in fiscal {y}.",
]


def fabrication(text: str, src: Source, rng: random.Random) -> str | None:
    template = rng.choice(_FABRICATED)
    return template.format(
        name=_short_name(src.chunk),
        v=rng.randint(40, 4_000),
        p=round(rng.uniform(3, 30), 1),
        small=f"{rng.uniform(5, 300):.2f}",
        count=rng.randint(12, 400),
        y=src.chunk.fiscal_year,
    )


PERTURB: dict[str, Callable[[str, Source, random.Random], str | None]] = {
    "number_change": number_change,
    "scale_swap": scale_swap,
    "period_swap": period_swap,
    "entity_swap": entity_swap,
    "direction_flip": direction_flip,
    "fabrication": fabrication,
}


# --------------------------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------------------------


def context_for(src: Source, index: HybridIndex) -> list[str]:
    """Chunk ids the checker gets: retrieval for the sentence (same company), source included."""
    hits = index.search(src.sentence.text, CONTEXT_K, tickers=[src.chunk.ticker])
    ids = [r.chunk.id for r in hits]
    if src.chunk.id not in ids:
        ids = [*ids[: CONTEXT_K - 1], src.chunk.id]
    return ids


def split_companies(tickers: Sequence[str], rng: random.Random) -> dict[str, str]:
    """Whole companies go to dev or test, so calibration never sees a test company's text.
    At least one company on each side when there are two or more."""
    n = len(tickers)
    n_dev = min(max(1, round(DEV_SHARE * n)), n - 1) if n > 1 else 0
    dev = set(rng.sample(sorted(tickers), n_dev))
    return {t: "dev" if t in dev else "test" for t in tickers}


def _item(
    src: Source, k: int, split: str, context: list[str],
    claim: str, label: str, kind: str, cited: int,
) -> BenchmarkItem:  # fmt: skip
    return BenchmarkItem(
        id=f"{src.chunk.ticker}-{k:04d}-{kind}",
        split=split,  # type: ignore[arg-type]
        ticker=src.chunk.ticker,
        section=src.chunk.section,
        kind="table" if src.sentence.is_table else "prose",
        claim=claim,
        cited_sources=[cited],
        label=label,  # type: ignore[arg-type]
        perturbation=kind,
        context_chunk_ids=context,
        source_chunk_id=src.chunk.id,
        source_sentence=src.sentence.text,
    )


def build(
    chunks: Sequence[Chunk],
    index: HybridIndex,
    *,
    per_company: int = PER_COMPANY,
    seed: int = SEED,
) -> list[BenchmarkItem]:
    rng = random.Random(seed)
    by_id = {c.id: c for c in chunks}
    pool = candidates(chunks)
    sources = sample(pool, per_company, rng)
    splits = split_companies(list(pool), rng)
    used: Counter[str] = Counter()
    items: list[BenchmarkItem] = []
    for k, src in enumerate(sources):
        s = src.sentence
        context = context_for(src, index)
        cite = context.index(src.chunk.id) + 1
        para = paraphrase(src)
        split = splits[src.chunk.ticker]
        items.append(_item(src, k, split, context, s.text, "supported", "none", cite))
        if para:
            items.append(_item(src, k, split, context, para, "supported", "paraphrase", cite))

        # Two negatives of different types: the least-used types that apply go first.
        options: dict[str, BenchmarkItem] = {}
        for kind, fn in PERTURB.items():
            base = para if kind == "scale_swap" and s.is_table and para else s.text
            out = fn(base, src, random.Random(f"{seed}-{k}-{kind}"))
            if out and out != base:
                options[kind] = _item(src, k, split, context, out, "hallucinated", kind, cite)
        numbers = _numbers_of(s.text)
        wrong = [
            n for n, cid in enumerate(context, 1)
            if cid != src.chunk.id and not numbers & _numbers_of(by_id[cid].text)
        ]  # fmt: skip
        if wrong:
            options["wrong_citation"] = _item(
                src, k, split, context, s.text, "hallucinated", "wrong_citation", wrong[0]
            )
        ranked = sorted(options, key=lambda t: (used[t], rng.random()))
        for kind in ranked[:2]:
            used[kind] += 1
            items.append(options[kind])
    return items


def write(items: Sequence[BenchmarkItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(it.model_dump_json() + "\n")


def read(path: Path = OUT) -> list[BenchmarkItem]:
    with path.open(encoding="utf-8") as f:
        return [BenchmarkItem.model_validate(json.loads(line)) for line in f if line.strip()]


def summary(items: Sequence[BenchmarkItem]) -> str:
    by_type = Counter(i.perturbation for i in items)
    by_split = Counter((i.split, i.label) for i in items)
    companies = {s: sorted({i.ticker for i in items if i.split == s}) for s in ("dev", "test")}
    n_sources = len({i.source_chunk_id + i.source_sentence for i in items})
    lines = [f"{len(items)} items from {n_sources} sentences"]
    lines += [f"  {t:<15} {n}" for t, n in sorted(by_type.items(), key=lambda x: -x[1])]
    for split in ("dev", "test"):
        lines.append(
            f"  {split}: {', '.join(companies[split])}: "
            f"{by_split[(split, 'supported')]} supported, "
            f"{by_split[(split, 'hallucinated')]} hallucinated"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--index", type=Path, help="index directory (default: FINRAG_INDEX_DIR)")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--per-company", type=int, default=PER_COMPANY)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()
    index_dir = args.index or settings.index_dir
    try:
        index = HybridIndex.load(index_dir, settings)
        chunks = read_chunks_jsonl(Path(index_dir) / "chunks.jsonl")
    except FileNotFoundError as exc:
        print(f"error: {exc} (run `finrag ingest data/raw && finrag index` first)", file=sys.stderr)
        return 1
    items = build(chunks, index, per_company=args.per_company, seed=args.seed)
    write(items, args.out)
    print(summary(items))
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
