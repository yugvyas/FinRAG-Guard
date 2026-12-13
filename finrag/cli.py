"""Command-line entry point: ``finrag ingest | ask | check | eval``.

Phase 1 implements ``ingest``; the other commands arrive with their phases.
"""

from __future__ import annotations

import argparse
import logging
import sys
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
