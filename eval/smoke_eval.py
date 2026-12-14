"""CI eval smoke test: the checker's F1 on a benchmark built from the two sample filings.

Builds the same kind of benchmark as eval/build_benchmark.py, but from data/sample (no
downloads, a few seconds), runs the default detector over every item, and exits 1 when F1 or
the numeric-corruption recall drops below its floor. The run is seeded and offline, so its
numbers only move when the code does; the floors sit a little under the measured values.

    python eval/smoke_eval.py [--min-f1 0.90] [--min-numeric-recall 0.90]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_benchmark import SEED, build
from run_eval import FULL, detector_metrics, per_type, run_checker

from finrag.config import Settings
from finrag.hallucination.checker import Checker
from finrag.ingest.loader import load_corpus
from finrag.retrieval.index import HybridIndex

ROOT = Path(__file__).resolve().parent.parent
MIN_F1 = 0.90
MIN_NUMERIC_RECALL = 0.90
NUMERIC_TYPES = ("number_change", "scale_swap", "period_swap")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", type=Path, default=ROOT / "data" / "sample")
    parser.add_argument("--min-f1", type=float, default=MIN_F1)
    parser.add_argument("--min-numeric-recall", type=float, default=MIN_NUMERIC_RECALL)
    args = parser.parse_args(argv)

    settings = Settings(llm_provider="offline", embedder="lsa", nli_backend="lexical")
    chunks = load_corpus(args.sample, settings).chunks
    index = HybridIndex.build(chunks, settings)
    items = build(chunks, index, per_company=25, seed=SEED)
    run = run_checker("smoke", Checker(settings, signals=FULL), items, {c.id: c for c in chunks})
    m = detector_metrics(run.labels(), run.preds(), run.risks())
    types = per_type(run)
    numeric = [types[t] for t in NUMERIC_TYPES if t in types]
    caught = sum(t["flagged"] * t["n"] for t in numeric)
    total = sum(t["n"] for t in numeric)
    numeric_recall = caught / total if total else 0.0

    print(f"{len(items)} claims from {len({c.doc_id for c in chunks})} sample filings")
    print(f"F1 {m['f1']:.3f} (floor {args.min_f1}), precision {m['precision']:.3f}, "
          f"recall {m['recall']:.3f}, AUROC {m['auroc']:.3f}")  # fmt: skip
    print(f"numeric-corruption recall {numeric_recall:.3f} (floor {args.min_numeric_recall})")
    for t, v in sorted(types.items()):
        print(f"  {t:<15} n={v['n']:<3} flagged {v['flagged']:.2f}")
    failed = []
    if m["f1"] < args.min_f1:
        failed.append(f"F1 {m['f1']:.3f} < {args.min_f1}")
    if numeric_recall < args.min_numeric_recall:
        failed.append(f"numeric recall {numeric_recall:.3f} < {args.min_numeric_recall}")
    if failed:
        print("FAIL: " + "; ".join(failed), file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
