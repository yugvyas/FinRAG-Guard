"""Collect real LLM claims for the hand-labelled set (the honest check on synthetic results).

Runs the retrieval questions through one LLM backend and appends every claim, with its
context, to eval/real_world_unlabelled.jsonl. Run it once per backend (e.g. a small Ollama
model and Claude), then label each line's "label" as "supported" or "hallucinated" against
its context chunks and save the labelled lines as eval/real_world.jsonl. `make eval` reports
that set separately.

    python eval/collect_real_claims.py --provider ollama
    python eval/collect_real_claims.py --provider anthropic
    python eval/collect_real_claims.py --provider ollama --questions q13 q25  # reruns
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from retrieval_eval import load_questions

from finrag.config import get_settings
from finrag.hallucination.claims import extract_claims
from finrag.llm.providers import LLMError
from finrag.pipeline import Pipeline

OUT = Path(__file__).resolve().parent / "real_world_unlabelled.jsonl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--provider", required=True, choices=["offline", "anthropic", "openai", "ollama"]
    )
    parser.add_argument("--model", help="override FINRAG_LLM_MODEL")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--questions", nargs="+", metavar="ID", help="only these question ids, e.g. q13 q25"
    )
    args = parser.parse_args(argv)
    updates: dict[str, object] = {"llm_provider": args.provider}
    if args.model:
        updates["llm_model"] = args.model
    settings = get_settings().model_copy(update=updates)
    pipeline = Pipeline.from_settings(settings)
    written = 0
    with args.out.open("a", encoding="utf-8") as f:
        for q in load_questions():
            if args.questions and q.id not in args.questions:
                continue
            try:
                result = pipeline.ask(q.question, check=False)
            except LLMError as exc:
                print(f"{q.id}: {exc}", file=sys.stderr)
                continue
            for claim in extract_claims(result.answer):
                row = {
                    "question_id": q.id,
                    "question": q.question,
                    "llm": result.llm,
                    "answer": result.answer,
                    "claim": claim.text,
                    "cited_sources": claim.cited_sources,
                    "context_chunk_ids": [r.chunk.id for r in result.sources],
                    "label": None,  # fill in: "supported" or "hallucinated"
                    "note": "",
                }
                f.write(json.dumps(row) + "\n")
                written += 1
    print(f"{written} claims from {pipeline.llm.name} → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
