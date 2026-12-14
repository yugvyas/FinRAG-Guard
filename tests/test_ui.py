"""The UI's pieces: answer highlighting, number marking, the hallucination injector, and the
Streamlit page itself (run headless, against an API that isn't there)."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from finrag.config import Settings
from finrag.hallucination.checker import Checker
from finrag.hallucination.perturb import (
    INJECTIONS,
    change_number,
    flip_direction,
    inject,
    swap_period,
    swap_scale,
)
from finrag.render import (
    bare_number,
    format_value,
    highlight_answer,
    highlight_numbers,
    numeric_rows,
    sentence_verdicts,
)
from finrag.schemas import ClaimResult, Verdict

ROOT = Path(__file__).resolve().parent.parent
ANSWER = (
    "Bluefin's fuel expense decreased to $455 million in 2024 [1]. "
    "Fuel: 455 (2024); 512 (2023) [2]. Bluefin operates container ships."
)


def _claim(sentence: int, verdict: Verdict, risk: float) -> ClaimResult:
    return ClaimResult(claim="x", sentence=sentence, verdict=verdict, risk=risk)


# --- rendering --------------------------------------------------------------------------------


def test_worst_verdict_per_sentence() -> None:
    claims = [
        _claim(0, Verdict.SUPPORTED, 0.1),
        _claim(0, Verdict.CONTRADICTED, 0.9),
        _claim(1, Verdict.UNVERIFIABLE, 0.4),
    ]
    assert sentence_verdicts(claims) == {
        0: (Verdict.CONTRADICTED, 0.9),
        1: (Verdict.UNVERIFIABLE, 0.4),
    }


def test_highlight_answer_marks_each_checked_sentence() -> None:
    html = highlight_answer(ANSWER, [_claim(0, Verdict.CONTRADICTED, 0.87)])
    assert 'title="contradicted, risk 0.87"' in html and "✗" in html
    assert html.count("<span") == 1  # unchecked sentences stay plain
    assert "Bluefin operates container ships." in html
    assert highlight_answer("<script>x</script> is $5 [1].", []).startswith("&lt;script&gt;")


def test_highlight_numbers_matches_whole_numbers_only() -> None:
    html = highlight_numbers("Fuel: 455 (2024); 4,550 and 1245; 45.5", ["455", "1,245"])
    assert html.count("<mark") == 2
    assert ">455<" in html and ">1245<" in html and "4,550" in html
    assert highlight_numbers("a < b", []) == "a &lt; b"


def test_numbers_and_values_for_display() -> None:
    assert bare_number("$1,245 million") == "1,245" and bare_number("(5.2)%") == "5.2"
    assert format_value(4.55e8, "currency") == "455 million"
    assert format_value(41.2, "percent") == "41.2%"
    assert format_value(7.46, "per_share") == "7.46" and format_value(None, "count") == ""


def test_numeric_rows_from_a_real_check() -> None:
    from finrag.schemas import Chunk

    chunk = Chunk(id="B::0", doc_id="B", company="Bluefin", ticker="BLFN", fiscal_year=2024,
                  section="7", text="Fuel expense was $455 million in 2024.")  # fmt: skip
    from finrag.schemas import Claim

    result = (
        Checker(Settings())
        .check_claims(
            [Claim(text="Fuel expense was $512 million in 2024", cited_sources=[1])], [chunk]
        )
        .claims[0]
    )
    rows = numeric_rows(result.numeric)
    assert rows[0]["claim value"] == "$512 million" and rows[0]["status"] == "mismatch"
    assert rows[0]["evidence value"] == "455 million"


# --- injecting a hallucination ---------------------------------------------------------------


def test_corruptions() -> None:
    rng = random.Random(0)
    changed = change_number("Revenue was $4.8 billion in 2024.", rng)
    assert changed and changed != "Revenue was $4.8 billion in 2024." and "2024" in changed
    assert swap_scale("Revenue was $4.8 billion.") == "Revenue was $4.8 million."
    assert swap_scale("Revenue was $4.8B.") == "Revenue was $4.8M."
    assert swap_period("Fuel: 455 (2024); 512 (2023)") == "Fuel: 455 (2023); 512 (2024)"
    assert swap_period("No numbers in 2024.") is None
    assert flip_direction("Sales rose 4%, up 2% on volume.") == "Sales fell 4%, down 2% on volume."


@pytest.mark.parametrize("kind", INJECTIONS)
def test_inject_keeps_citations_and_changes_one_sentence(kind: str) -> None:
    answer = "Fuel expense decreased to $455 million in 2024 [1]. The fleet has 12 ships [2]."
    injection = inject(answer, kind=kind, seed=3)
    assert injection is not None and injection.kind == kind
    assert injection.corrupted != injection.original
    assert injection.corrupted.endswith(f"[{injection.sentence + 1}].")
    assert injection.answer.count("[1]") == 1 and injection.answer.count("[2]") == 1
    untouched = 1 - injection.sentence
    assert answer.split(". ")[untouched].rstrip(".") in injection.answer


def test_inject_needs_a_number() -> None:
    assert inject("Bluefin operates container ships [1].", seed=1) is None
    with pytest.raises(ValueError, match="unknown injection"):
        inject("Revenue was $5 million [1].", kind="vibes")


def test_injected_answer_gets_flagged() -> None:
    from finrag.ingest.loader import load_corpus
    from finrag.retrieval.index import HybridIndex

    index = HybridIndex.build(load_corpus(ROOT / "data" / "sample").chunks, Settings())
    sources = index.search("What was Bluefin's fuel expense in 2024?")
    n = next(i for i, r in enumerate(sources, 1) if "$455 million" in r.chunk.text)
    answer = f"Bluefin's fuel expense decreased to $455 million in 2024 [{n}]."
    checker = Checker(Settings())
    assert not checker.check(answer, sources).flagged
    for seed in range(5):
        injection = inject(answer, seed=seed)
        assert injection is not None
        assert checker.check(injection.answer, sources).flagged, injection


# --- the Streamlit page ----------------------------------------------------------------------


def test_streamlit_page_renders_without_the_api(monkeypatch: pytest.MonkeyPatch) -> None:
    testing = pytest.importorskip("streamlit.testing.v1")
    from finrag.config import get_settings

    # Port 9 (discard): nothing listens there, even when a dev API runs on 8000.
    monkeypatch.setenv("FINRAG_API_URL", "http://127.0.0.1:9")
    get_settings.cache_clear()
    try:
        at = testing.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=30)
        at.run()
    finally:
        get_settings.cache_clear()
    assert not at.exception
    assert at.title[0].value == "FinRAG-Guard"
    assert any("Can't reach the API" in e.value for e in at.error)
    assert [t.label for t in at.tabs] == ["Ask", "Sources", "Check my own answer"]
