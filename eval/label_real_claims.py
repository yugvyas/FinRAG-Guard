"""Hand-label the real LLM claims from collect_real_claims.py, one at a time, in the terminal.

Shows each claim with the text of the sources it cites (the checker's verdict is never shown,
so the labels stay independent of it) and appends your label to eval/real_world.jsonl after
every claim, so you can stop with q and pick up where you left off.

    python eval/label_real_claims.py            # label what is left
    python eval/label_real_claims.py --status   # counts only

Labels (the same two the synthetic benchmark uses):
    s  supported     every fact in the claim is stated by its cited source(s), or follows from
                     them by simple arithmetic (a sum, a difference, a percentage change)
    h  hallucinated  any fact is wrong, missing from the sources, from a different period or
                     company, or only found in a source the claim does not cite
    x  not a claim   no factual content to check ("The filing does not say."): kept out of
                     the metrics
Other keys: a  show every retrieved source, not only the cited ones;  n  add a note;
            u  undo the last label (shows that claim again);  k  skip for now;  q  quit.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

from finrag.ingest.loader import read_chunks_jsonl
from finrag.schemas import Chunk

ROOT = Path(__file__).resolve().parent.parent
UNLABELLED = ROOT / "eval" / "real_world_unlabelled.jsonl"
LABELLED = ROOT / "eval" / "real_world.jsonl"
CHUNKS = ROOT / "artifacts" / "index" / "chunks.jsonl"
LABELS = {"s": "supported", "h": "hallucinated", "x": "n/a"}

# A figure as printed: "97,690", "$97.69", "6.13", "(5,349)". Years come out too, which is fine
# here: they are only highlighted to help the eye, never compared.
_FIGURE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_BOLD, _HIT, _DIM, _OFF = "\033[1m", "\033[1;30;43m", "\033[2m", "\033[0m"


def key(row: Mapping[str, object]) -> tuple[str, str, str]:
    """One claim of one answer: the same claim text from another model is labelled apart."""
    return (str(row["llm"]), str(row["question_id"]), str(row["claim"]))


def read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def remaining(
    unlabelled: Iterable[dict[str, object]], labelled: Iterable[dict[str, object]]
) -> list[dict[str, object]]:
    """Unlabelled rows not yet in the labelled file, in order, without duplicates."""
    done = {key(r) for r in labelled}
    out: list[dict[str, object]] = []
    for row in unlabelled:
        if key(row) not in done:
            done.add(key(row))
            out.append(row)
    return out


def append_label(path: Path, row: Mapping[str, object]) -> None:
    """Add one labelled row and flush it, so a crash or Ctrl-C loses nothing."""
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(dict(row)) + "\n")


def drop_last_label(path: Path) -> dict[str, object] | None:
    """Remove the file's last labelled row and return it unlabelled (its note kept)."""
    rows = read_jsonl(path)
    if not rows:
        return None
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]), encoding="utf-8")
    return {**rows[-1], "label": None}


def highlight(text: str, claim: str, color: bool = True) -> str:
    """The source text with every figure that also appears in the claim highlighted."""
    wanted = {m.group(0) for m in _FIGURE.finditer(claim)}
    if not color or not wanted:
        return text
    return _FIGURE.sub(
        lambda m: f"{_HIT}{m.group(0)}{_OFF}" if m.group(0) in wanted else m.group(0), text
    )


def source_block(n: int, chunk: Chunk, claim: str, color: bool = True) -> str:
    head = f"[{n}] {chunk.ticker} FY{chunk.fiscal_year} Item {chunk.section}"
    if chunk.is_table:
        head += " (table" + (f", {chunk.caption}" if chunk.caption else "") + ")"
    body = highlight(chunk.text, claim, color)
    return f"{_BOLD if color else ''}{head}{_OFF if color else ''}\n{body}"


def show(
    row: Mapping[str, object], chunks: Mapping[str, Chunk], *, every: bool, color: bool
) -> str:
    ids = [str(c) for c in row["context_chunk_ids"]]  # type: ignore[union-attr]
    cited = [int(n) for n in row["cited_sources"]]  # type: ignore[union-attr]
    picked = range(1, len(ids) + 1) if every or not cited else cited
    parts = [
        f"{_DIM if color else ''}Q: {row['question']}{_OFF if color else ''}",
        f"{_BOLD if color else ''}CLAIM: {row['claim']}{_OFF if color else ''}",
        "cites: " + (", ".join(f"[{n}]" for n in cited) or "nothing"),
        "",
    ]
    for n in picked:
        if 1 <= n <= len(ids) and ids[n - 1] in chunks:
            parts.append(source_block(n, chunks[ids[n - 1]], str(row["claim"]), color))
        else:
            parts.append(f"[{n}] (no such source in this answer's context)")
        parts.append("")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--status", action="store_true", help="print counts and exit")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument(
        "--split", choices=("test", "dev"), default="test",
        help="test (default): held out, never used to change the checker; dev: may be",
    )  # fmt: skip
    args = parser.parse_args(argv)
    labelled = read_jsonl(LABELLED)
    todo = remaining(read_jsonl(UNLABELLED), labelled)
    counts = {v: sum(r.get("label") == v for r in labelled) for v in LABELS.values()}
    print(f"labelled {len(labelled)} ({counts}), left {len(todo)}")
    if args.status or not todo:
        return 0
    chunks = {c.id: c for c in read_chunks_jsonl(CHUNKS)}
    color = not args.no_color and sys.stdout.isatty()
    # A queue rather than a for loop: undo puts the un-labelled claim back in front.
    queue, done = list(todo), 0
    while queue:
        row = queue.pop(0)
        every, note = False, str(row.get("note") or "")
        while True:
            print("\n" + "=" * 96 + f"\nlabelled {done} this session, {len(queue) + 1} left")
            if note:
                print(f"note: {note}")
            print(show(row, chunks, every=every, color=color))
            choice = input("[s]upported [h]allucinated [x] not a claim | [a]ll sources [n]ote "
                           "[u]ndo last [k]skip [q]uit > ").strip().lower()  # fmt: skip
            if choice == "a":
                every = True
            elif choice == "n":
                note = input("note: ").strip()
            elif choice in LABELS:
                append_label(
                    LABELLED, {**row, "label": LABELS[choice], "note": note, "split": args.split}
                )
                done += 1
                break
            elif choice == "u":
                last = drop_last_label(LABELLED)
                if last is None:
                    print("nothing to undo")
                    continue
                print(f"undid: {last['claim']}")
                queue[:0] = [last, {**row, "note": note}]
                done = max(done - 1, 0)
                break
            elif choice == "k":
                break
            elif choice == "q":
                print(f"saved to {LABELLED}")
                return 0
            else:
                print(f"? {choice!r} is not a key here: type one letter (s, h, x, a, n, u, k or q)")
    print(f"all done: {LABELLED}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
