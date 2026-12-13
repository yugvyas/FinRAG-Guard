"""Retrieval eval: Recall@1/3/6, MRR@6 and nDCG@6 for bm25 / dense / hybrid / hybrid + rerank.

A retrieved chunk is a hit when it belongs to the question's company and contains one of the
question's gold evidence phrases (whitespace-normalised), so the eval survives changes to chunking.
A question lists every phrase in the filings that states its answer (e.g. the MD&A sentence and the
income-statement row): the alternatives were found by searching the whole corpus for the answer
value, never from one system's results, so they favour no system.

    python eval/retrieval_eval.py                    # uses FINRAG_INDEX_DIR, writes eval/reports/
    python eval/retrieval_eval.py --update-readme    # also refreshes the README ablation table
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from finrag.config import get_settings
from finrag.retrieval.index import HybridIndex
from finrag.schemas import Chunk

logger = logging.getLogger("retrieval_eval")

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval" / "questions.jsonl"
REPORTS = ROOT / "eval" / "reports"
README = ROOT / "README.md"
README_START = "<!-- retrieval-ablation:start -->"
README_END = "<!-- retrieval-ablation:end -->"
K = 6
CUTOFFS = (1, 3, 6)
# (label, search mode, rerank)
SYSTEMS: list[tuple[str, str, bool]] = [
    ("bm25", "bm25", False),
    ("dense", "dense", False),
    ("hybrid", "hybrid", False),
    ("hybrid+rerank", "hybrid", True),
]


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    ticker: str
    fiscal_year: int
    kind: str
    evidence: tuple[str, ...]


def _ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def load_questions(path: Path = QUESTIONS) -> list[Question]:
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [Question(**{**r, "evidence": tuple(r["evidence"])}) for r in rows]


def is_hit(chunk: Chunk, q: Question) -> bool:
    if chunk.ticker != q.ticker:
        return False
    text = _ws(chunk.text)
    return any(_ws(e) in text for e in q.evidence)


def ndcg(hits: list[bool], n_relevant: int, k: int = K) -> float:
    """Binary-gain nDCG@k; the ideal ranking puts min(n_relevant, k) hits first."""
    dcg = sum(1 / math.log2(i + 2) for i, h in enumerate(hits[:k]) if h)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(n_relevant, k)))
    return dcg / ideal if ideal else 0.0


def score_run(hits_per_q: list[list[bool]], n_relevant: list[int]) -> dict[str, float]:
    n = len(hits_per_q)
    first = [next((i + 1 for i, h in enumerate(hits) if h), None) for hits in hits_per_q]
    out = {f"recall@{k}": sum(r is not None and r <= k for r in first) / n for k in CUTOFFS}
    out["mrr@6"] = sum(1 / r for r in first if r is not None) / n
    out["ndcg@6"] = sum(ndcg(h, m) for h, m in zip(hits_per_q, n_relevant, strict=True)) / n
    return out


def rerank_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return False
    return True


def evaluate(index: HybridIndex, questions: list[Question], *, rerank: bool) -> dict[str, Any]:
    n_relevant = [sum(is_hit(c, q) for c in index.chunks) for q in questions]
    missing = [q.id for q, m in zip(questions, n_relevant, strict=True) if m == 0]
    if missing:
        raise ValueError(f"Gold evidence not found in the index for: {', '.join(missing)}")

    systems: dict[str, Any] = {}
    for label, mode, use_rerank in SYSTEMS:
        if use_rerank and not rerank:
            systems[label] = {"skipped": "re-ranking needs the ml extra (pip install -e '.[ml]')"}
            continue
        hits_per_q: list[list[bool]] = []
        per_question: list[dict[str, Any]] = []
        start = time.perf_counter()
        for q in questions:
            results = index.search(q.question, K, mode=mode, rerank=use_rerank)  # type: ignore[arg-type]
            hits = [is_hit(r.chunk, q) for r in results]
            hits_per_q.append(hits)
            rank = next((i + 1 for i, h in enumerate(hits) if h), None)
            per_question.append(
                {"id": q.id, "rank": rank, "top": results[0].chunk.id if results else None}
            )
        elapsed = time.perf_counter() - start
        by_kind: dict[str, list[int]] = defaultdict(list)
        for i, q in enumerate(questions):
            by_kind[q.kind].append(i)
        systems[label] = {
            "metrics": score_run(hits_per_q, n_relevant),
            "by_kind": {
                kind: score_run([hits_per_q[i] for i in idx], [n_relevant[i] for i in idx])
                for kind, idx in sorted(by_kind.items())
            },
            "ms_per_query": 1000 * elapsed / len(questions),
            "misses": [p["id"] for p in per_question if p["rank"] is None],
            "per_question": per_question,
        }
    return systems


def render_table(report: dict[str, Any]) -> str:
    cols = [f"recall@{k}" for k in CUTOFFS] + ["mrr@6", "ndcg@6"]
    lines = [
        "| System | "
        + " | ".join(
            c.replace("recall", "Recall").replace("mrr", "MRR").replace("ndcg", "nDCG")
            for c in cols
        )
        + " | ms/query |",
        "|---" * (len(cols) + 2) + "|",
    ]
    for label, res in report["systems"].items():
        if "skipped" in res:
            lines.append(
                f"| {label} | " + " | ".join("-" for _ in cols) + f" | skipped: {res['skipped']} |"
            )
            continue
        m = res["metrics"]
        lines.append(
            f"| {label} | "
            + " | ".join(f"{m[c]:.3f}" for c in cols)
            + f" | {res['ms_per_query']:.0f} |"
        )
    return "\n".join(lines)


def render_markdown(report: dict[str, Any]) -> str:
    meta = report["index"]
    out = [
        f"# Retrieval eval — {report['date']}",
        "",
        f"{report['n_questions']} questions (`eval/questions.jsonl`) over "
        f"{meta['n_chunks']:,} chunks from {meta['n_filings']} filings; dense embedder "
        f"`{meta['embedder']}`. A hit is a top-{K} chunk from the right company that contains "
        "one of the question's gold evidence phrases.",
        "",
        render_table(report),
        "",
        "## Recall@6 by question kind",
        "",
    ]
    ran = {k: v for k, v in report["systems"].items() if "metrics" in v}
    kinds = sorted({kind for v in ran.values() for kind in v["by_kind"]})
    counts = report["kinds"]
    out.append("| Kind | n | " + " | ".join(ran) + " |")
    out.append("|---" * (len(ran) + 2) + "|")
    for kind in kinds:
        cells = " | ".join(f"{v['by_kind'][kind]['recall@6']:.2f}" for v in ran.values())
        out.append(f"| {kind} | {counts[kind]} | {cells} |")
    out += ["", "## Misses at 6", ""]
    for label, v in ran.items():
        out.append(f"- **{label}**: {', '.join(v['misses']) or 'none'}")
    return "\n".join(out) + "\n"


def update_readme(table: str, report_name: str, readme: Path = README) -> None:
    text = readme.read_text(encoding="utf-8")
    block = (
        f"{README_START}\n{table}\n\n_Generated by `eval/retrieval_eval.py`; "
        f"full report: [`eval/reports/{report_name}`](eval/reports/{report_name})._\n{README_END}"
    )
    if README_START in text:
        text = re.sub(
            re.escape(README_START) + r".*?" + re.escape(README_END),
            lambda _: block,
            text,
            flags=re.S,
        )
    else:
        text = text.rstrip() + "\n\n## Retrieval ablation\n\n" + block + "\n"
    readme.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--index", type=Path, help="index directory (default: FINRAG_INDEX_DIR)")
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--out", type=Path, default=REPORTS)
    parser.add_argument("--no-rerank", action="store_true", help="skip hybrid+rerank")
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    settings = get_settings()
    index = HybridIndex.load(args.index or settings.index_dir, settings)
    questions = load_questions(args.questions)
    rerank = not args.no_rerank and rerank_available()
    systems = evaluate(index, questions, rerank=rerank)
    kinds: dict[str, int] = defaultdict(int)
    for q in questions:
        kinds[q.kind] += 1
    report = {
        "date": date.today().isoformat(),
        "n_questions": len(questions),
        "kinds": dict(sorted(kinds.items())),
        "index": {
            "n_chunks": len(index),
            "n_filings": len({c.doc_id for c in index.chunks}),
            "embedder": index.embedder.name,
        },
        "systems": systems,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"retrieval_{report['date']}"
    (args.out / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.out / f"{stem}.md").write_text(render_markdown(report), encoding="utf-8")
    print(render_table(report))
    print(f"\nWrote {args.out / stem}.json and .md")
    if args.update_readme:
        update_readme(render_table(report), f"{stem}.md")
        print("Updated README.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
