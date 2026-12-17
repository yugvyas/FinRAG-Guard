"""The hand-labelling tool's pure parts: resuming, highlighting and the source view."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from finrag.schemas import Chunk

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("label_tool", ROOT / "eval" / "label_real_claims.py")
assert _spec and _spec.loader
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def row(qid: str, claim: str, llm: str = "ollama:qwen3:8b", cited: list[int] | None = None) -> dict:
    return {"llm": llm, "question_id": qid, "question": "Q?", "claim": claim,
            "cited_sources": cited or [1], "context_chunk_ids": ["c1", "c2"]}  # fmt: skip


def test_remaining_skips_labelled_and_duplicates() -> None:
    todo = [row("q1", "A [1]."), row("q1", "B [1]."), row("q1", "A [1]."), row("q1", "A", "x")]
    left = tool.remaining(todo, [row("q1", "B [1].")])
    assert [(r["claim"], r["llm"]) for r in left] == [("A [1].", "ollama:qwen3:8b"), ("A", "x")]


def test_highlight_marks_only_the_claims_figures() -> None:
    text = "Total revenues: 97,690 (2024); 96,773 (2023)"
    out = tool.highlight(text, "Revenue was 97,690 million in 2024.")
    assert f"{tool._HIT}97,690{tool._OFF}" in out and "96,773" in out
    assert f"{tool._HIT}96,773" not in out
    assert tool.highlight(text, "Revenue rose.") == text


def test_show_lists_cited_sources_then_all_on_request() -> None:
    chunks = {
        c: Chunk(
            id=c,
            doc_id="T",
            company="Tesla",
            ticker="TSLA",
            fiscal_year=2024,
            section="7",
            text=f"text of {c}",
        )
        for c in ("c1", "c2")
    }
    r = row("q1", "Claim [2].", cited=[2])
    cited = tool.show(r, chunks, every=False, color=False)
    assert "text of c2" in cited and "text of c1" not in cited
    everything = tool.show(r, chunks, every=True, color=False)
    assert "text of c1" in everything and "text of c2" in everything
    assert "[3] (no such source" in tool.show(row("q1", "C [3].", cited=[3]), chunks, every=False,
                                              color=False)  # fmt: skip


def test_undo_removes_the_last_label_and_keeps_its_note(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    assert tool.drop_last_label(path) is None
    tool.append_label(path, {**row("q1", "A [1]."), "label": "supported", "note": ""})
    tool.append_label(path, {**row("q1", "B [1]."), "label": "hallucinated", "note": "why"})
    last = tool.drop_last_label(path)
    assert last is not None and last["claim"] == "B [1]." and last["label"] is None
    assert last["note"] == "why"
    assert [r["claim"] for r in tool.read_jsonl(path)] == ["A [1]."]
    assert tool.remaining([row("q1", "A [1]."), last], tool.read_jsonl(path)) == [last]
