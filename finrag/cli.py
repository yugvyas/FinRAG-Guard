"""Command-line entry point: ``finrag ingest | ask | check | eval``.

``ingest`` (Phase 1), ``index`` and ``search`` (Phase 2), ``ask`` (Phase 3) and ``check``
(Phase 4) exist so far; ``eval`` arrives with Phase 5.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from finrag import __version__
from finrag.config import get_settings

if TYPE_CHECKING:
    from finrag.schemas import CheckReport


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


def _print_report(report: CheckReport | None) -> None:
    if report is None:
        return
    if not report.claims:
        print("\nCheck: no factual claims to verify.")
        return
    print("\nCheck:")
    for c in report.claims:
        cites = "".join(f"[{n}]" for n in c.cited_sources) or "[-]"
        print(f"  {c.verdict.value:<12} risk {c.risk:.2f}  {cites} {c.claim}")
        for reason in c.reasons:
            if not reason.startswith("nli:"):
                print(f"      - {reason}")
    flag = "FLAGGED" if report.flagged else "ok"
    print(f"  faithfulness {report.faithfulness:.2f}, hallucination rate "
          f"{report.hallucination_rate:.2f}, max risk {report.max_risk:.2f}: {flag}")  # fmt: skip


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
        result = pipeline.ask(
            args.question, args.k, tickers=args.ticker or None, check=not args.no_check
        )
    except (LLMError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(result.model_dump_json(indent=2))
        return 0
    print(result.answer)
    times = ", ".join(f"{k} {v:.0f} ms" for k, v in result.timings_ms.items())
    print(f"\n({result.llm}; {times})")
    _print_report(result.report)
    print("\nSources:")
    for n, r in enumerate(result.sources, 1):
        c = r.chunk
        print(f"  [{n}] {c.ticker} FY{c.fiscal_year} Item {c.section} {c.section_title}  {c.id}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    import json

    from finrag.hallucination.checker import Checker
    from finrag.hallucination.evidence import chunks_from_json
    from finrag.retrieval.index import HybridIndex
    from finrag.schemas import Chunk
    from finrag.text import extract_citations, split_sentences

    settings = get_settings()
    answer = sys.stdin.read() if args.answer == "-" else args.answer
    try:
        context: list[Chunk]
        if args.from_json or args.context:
            data = json.loads(Path(args.from_json or args.context).read_text(encoding="utf-8"))
            if args.from_json and not answer:
                answer = str(data.get("answer", ""))
            context = chunks_from_json(data)
        else:
            # No context given: retrieve it with the question, or with the answer itself.
            query = args.question or " ".join(
                extract_citations(s)[0] for s in split_sentences(answer or "")
            )
            index = HybridIndex.load(args.index or settings.index_dir, settings)
            context = [r.chunk for r in index.search(query, args.k, tickers=args.ticker or None)]
        if not answer:
            raise ValueError("no answer to check: pass it as an argument, '-' or --from-json")
        report = Checker.from_settings(settings).check(answer, context)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(answer.strip())
        _print_report(report)
        print("\nSources:")
        for n, c in enumerate(context, 1):
            print(f"  [{n}] {c.ticker or '-'} FY{c.fiscal_year or '?'} {c.id}")
    return 2 if args.fail_on_flag and report.flagged else 0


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
    ask.add_argument("--no-check", action="store_true", help="skip the hallucination check")
    ask.set_defaults(func=_cmd_ask)

    check = sub.add_parser(
        "check",
        help="check an answer's claims against its sources",
        description="Label each claim supported / contradicted / unverifiable with a risk "
        "score. Sources come from --from-json (a `finrag ask --json` result), --context (a JSON "
        "list of chunks or strings), or are retrieved with --question (default: the answer).",
    )
    check.add_argument("answer", nargs="?", default="", help="answer text with [n] citations, or -")
    check.add_argument("--question", help="retrieve the sources with this question")
    check.add_argument("--context", type=Path, help="JSON file: list of chunks or strings")
    check.add_argument("--from-json", type=Path, help="a RAGAnswer JSON from `finrag ask --json`")
    check.add_argument("-k", type=int, default=None, help="sources to retrieve")
    check.add_argument("--ticker", action="append", help="restrict retrieval to a ticker")
    check.add_argument("--index", type=Path, help="default: FINRAG_INDEX_DIR")
    check.add_argument("--json", action="store_true", help="print the CheckReport as JSON")
    check.add_argument(
        "--fail-on-flag", action="store_true", help="exit 2 if the answer is flagged"
    )
    check.set_defaults(func=_cmd_check)

    serve = sub.add_parser("serve", help="run the HTTP API (needs the api extra)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true", help="restart on code changes")
    serve.set_defaults(func=_cmd_serve)
    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print("The API needs the api extra: pip install -e '.[api]'", file=sys.stderr)
        return 1
    uvicorn.run("finrag.api.main:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
