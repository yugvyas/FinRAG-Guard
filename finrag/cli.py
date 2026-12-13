"""Command-line entry point: ``finrag ingest | ask | check | eval``.

``ingest`` (Phase 1), ``index`` and ``search`` (Phase 2) and ``ask`` (Phase 3) exist so far;
``check`` and ``eval`` arrive with their phases.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from finrag import __version__
from finrag.config import get_settings


def _cmd_ingest(args: argparse.Namespace) -> int:
    from finrag.ingest.loader import format_stats, load_corpus, write_chunks_jsonl

    settings = get_settings()
    folder: Path = args.path or settings.sample_dir
    out: Path = args.out or settings.index_dir / "chunks.jsonl"
    corpus = load_corpus(folder, settings)
    write_chunks_jsonl(corpus.chunks, out)
    print(format_stats(corpus.stats))
    print(f"\nWrote {len(corpus.chunks)} chunks to {out}")
    missing = [st.doc_id for st in corpus.stats if st.missing_required]
    if missing:
        print(f"Missing Item 7 or 8 in: {', '.join(missing)}", file=sys.stderr)
        return 1 if args.strict else 0
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    from finrag.ingest.loader import read_chunks_jsonl
    from finrag.retrieval.index import HybridIndex

    settings = get_settings()
    chunks_path: Path = args.chunks or settings.index_dir / "chunks.jsonl"
    out: Path = args.out or settings.index_dir
    if not chunks_path.exists():
        print(f"{chunks_path} not found; run `finrag ingest` first", file=sys.stderr)
        return 1
    chunks = read_chunks_jsonl(chunks_path)
    start = time.perf_counter()
    index = HybridIndex.build(chunks, settings)
    index.save(out)
    print(
        f"Indexed {len(index)} chunks from {len({c.doc_id for c in chunks})} filings "
        f"(embedder={index.embedder.name}, dims={index.vectors.shape[1]}) "
        f"in {time.perf_counter() - start:.1f}s → {out}"
    )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    from finrag.retrieval.index import HybridIndex

    settings = get_settings()
    index = HybridIndex.load(args.index or settings.index_dir, settings)
    intent = index.route(args.query)
    print(f"route: tickers={intent.tickers or 'all'} fiscal_years={intent.fiscal_years or '-'}")
    results = index.search(args.query, args.k, mode=args.mode, rerank=args.rerank)
    for rank, r in enumerate(results, 1):
        c = r.chunk
        ranks = f"bm25={r.bm25_rank or '-'} dense={r.dense_rank or '-'}"
        if r.rerank_score is not None:
            ranks += f" rerank={r.rerank_score:.2f}"
        print(f"\n[{rank}] {c.id}  score={r.score:.4f}  {ranks}")
        print(f"    {c.context_header()}{'  (table)' if c.is_table else ''}")
        body = c.text.replace("\n", " / ")
        print(f"    {body[:300]}{'...' if len(body) > 300 else ''}")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from finrag.llm.providers import LLMError
    from finrag.pipeline import Pipeline

    settings = get_settings()
    updates = {"llm_provider": args.provider} if args.provider else {}
    if args.model:
        updates["llm_model"] = args.model
    if updates:
        settings = settings.model_copy(update=updates)
    try:
        pipeline = Pipeline.from_settings(settings, args.index)
        result = pipeline.ask(args.question, args.k, tickers=args.ticker or None)
    except (LLMError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(result.model_dump_json(indent=2))
        return 0
    print(result.answer)
    print(f"\n({result.llm}; retrieve {result.timings_ms['retrieve']:.0f} ms, "
          f"generate {result.timings_ms['generate']:.0f} ms)")  # fmt: skip
    print("\nSources:")
    for n, r in enumerate(result.sources, 1):
        c = r.chunk
        print(f"  [{n}] {c.ticker} FY{c.fiscal_year} Item {c.section} {c.section_title}  {c.id}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="finrag", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="log per-filing progress")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="parse and chunk a folder of 10-K filings")
    ingest.add_argument(
        "path", nargs="?", type=Path, help="folder of filings (default: FINRAG_SAMPLE_DIR)"
    )
    ingest.add_argument("--out", type=Path, help="chunks JSONL (default: <index_dir>/chunks.jsonl)")
    ingest.add_argument(
        "--strict", action="store_true", help="exit 1 if any filing lacks Item 7 or Item 8"
    )
    ingest.set_defaults(func=_cmd_ingest)

    index = sub.add_parser("index", help="build the hybrid search index from chunks.jsonl")
    index.add_argument("--chunks", type=Path, help="default: <index_dir>/chunks.jsonl")
    index.add_argument("--out", type=Path, help="default: FINRAG_INDEX_DIR")
    index.set_defaults(func=_cmd_index)

    search = sub.add_parser("search", help="retrieve chunks for a question")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=None, help="results (default: FINRAG_TOP_K)")
    search.add_argument("--mode", choices=["hybrid", "bm25", "dense"], default="hybrid")
    search.add_argument(
        "--rerank", action=argparse.BooleanOptionalAction, default=None,
        help="cross-encoder re-rank (default: FINRAG_RERANK; needs the ml extra)",
    )  # fmt: skip
    search.add_argument("--index", type=Path, help="default: FINRAG_INDEX_DIR")
    search.set_defaults(func=_cmd_search)

    ask = sub.add_parser("ask", help="answer a question with cited sources")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=None, help="sources (default: FINRAG_TOP_K)")
    ask.add_argument(
        "--provider", choices=["offline", "anthropic", "openai", "ollama"],
        help="override FINRAG_LLM_PROVIDER",
    )  # fmt: skip
    ask.add_argument("--model", help="override FINRAG_LLM_MODEL")
    ask.add_argument("--ticker", action="append", help="restrict to a ticker (repeatable)")
    ask.add_argument("--index", type=Path, help="default: FINRAG_INDEX_DIR")
    ask.add_argument("--json", action="store_true", help="print the full RAGAnswer as JSON")
    ask.set_defaults(func=_cmd_ask)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
