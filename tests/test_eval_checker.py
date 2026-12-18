"""Phase 5 eval scripts: the benchmark generator, the metrics, the report and the charts.

Runs on the two fictional sample filings, so it needs no downloaded data or network.
"""

from __future__ import annotations

import importlib.util
import random
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from finrag.config import Settings
from finrag.ingest.loader import load_corpus
from finrag.retrieval.index import HybridIndex
from finrag.schemas import BenchmarkItem, Chunk, ContextSentence

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "eval" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bb = _load("build_benchmark")
ev = _load("run_eval")
charts = _load("charts")


def _chunk(text: str, *, table: bool = False, caption: str | None = None) -> Chunk:
    return Chunk(
        id="NWRB_FY2024_10-K::item7::0003",
        doc_id="NWRB_FY2024_10-K",
        company="NORTHWIND REGIONAL BANCORP INC",
        ticker="NWRB",
        fiscal_year=2024,
        section="7",
        is_table=table,
        caption=caption,
        text=text,
    )


def _source(text: str, *, rows: list[str] | None = None, caption: str | None = None) -> object:
    table = rows is not None
    chunk = _chunk("\n".join(rows) if rows else text, table=table, caption=caption)
    sentence = ContextSentence(
        text=text,
        chunk_id=chunk.id,
        source_index=1,
        fiscal_year=2024,
        scale=1e6 if caption else None,
        is_table=table,
        company=chunk.company,
        ticker="NWRB",
        caption=caption,
    )
    return bb.Source(sentence, chunk, rows or [])


RNG = random.Random(0)


# --- perturbations ---------------------------------------------------------------------------


def test_number_change_moves_one_number_by_5_to_40_percent() -> None:
    text = "Net interest income increased to $1,245 million in 2024."
    out = bb.number_change(text, _source(text), random.Random(3))
    assert out and out != text
    old, new = 1245, float(re.search(r"\$([\d,]+)", out).group(1).replace(",", ""))
    assert 0.05 <= abs(new - old) / old <= 0.40
    assert "2024" in out  # years are not values


def test_scale_swap() -> None:
    text = "Deposits were $8.2 billion at year end."
    assert bb.scale_swap(text, _source(text), RNG) == "Deposits were $8.2 million at year end."
    assert bb.scale_swap("Fuel: 455 (2024)", _source("Fuel: 455 (2024)"), RNG) is None


def test_period_swap_prose_and_table() -> None:
    one = "Revenue was $900 million in 2024."
    assert bb.period_swap(one, _source(one), RNG) == "Revenue was $900 million in 2023."
    two = "Revenue was $900 million in 2024 and $800 million in 2023."
    assert bb.period_swap(two, _source(two), RNG) == (
        "Revenue was $900 million in 2023 and $800 million in 2024."
    )
    row = "Fuel: 455 (2024); 512 (2023)"
    src = _source(row, rows=[row])
    assert bb.period_swap(row, src, RNG) == "Fuel: 455 (2023); 512 (2024)"
    same = "Fuel: 455 (2024); 456 (2023)"  # within 5%: not a real error, so no swap
    assert bb.period_swap(same, _source(same, rows=[same]), RNG) is None


def test_entity_swap_uses_another_row_or_metric() -> None:
    rows = ["Fuel: 455 (2024); 512 (2023)", "Salaries: 1,200 (2024); 1,150 (2023)"]
    src = _source(rows[0], rows=rows)
    assert bb.entity_swap(rows[0], src, RNG) == "Salaries: 455 (2024); 512 (2023)"
    text = "Net income was $310 million."
    assert bb.entity_swap(text, _source(text), RNG) == "Operating income was $310 million."


def test_direction_flip() -> None:
    text = "Loans increased 4% while deposits fell, and fees were up 3%."
    assert bb.direction_flip(text, _source(text), RNG) == (
        "Loans decreased 4% while deposits rose, and fees were down 3%."
    )
    assert bb.direction_flip("We set up 3 branches.", _source("x"), RNG) is None


def test_fabrication_names_the_company_and_year() -> None:
    out = bb.fabrication("x", _source("x"), random.Random(1))
    assert out and "2024" in out and out.split()[0].startswith("Northwind")


def test_paraphrase_prose_and_table_row() -> None:
    text = "Revenue increased approximately 5% due to higher volume."
    assert bb.paraphrase(_source(text)) == "Revenue rose about 5% because of higher volume."
    row = "Fuel: 455 (2024); 512 (2023)"
    out = bb.paraphrase(_source(row, rows=[row], caption="(in millions)"))
    assert out == "Northwind reported fuel of 455 million in fiscal 2024."
    assert bb.paraphrase(_source("Nothing to rewrite here at all.")) is None


# --- sampling and the whole build -------------------------------------------------------------


def test_allocate_is_proportional_and_capped() -> None:
    alloc = bb.allocate({"7": 60, "8": 30, "1": 10}, 20)
    assert sum(alloc.values()) == 20
    assert alloc["7"] > alloc["8"] > alloc["1"] >= 1
    assert bb.allocate({"7": 3, "8": 2}, 10) == {"7": 3, "8": 2}


def test_split_keeps_companies_whole() -> None:
    split = bb.split_companies([f"T{i}" for i in range(10)], random.Random(0))
    assert sorted(split.values()).count("dev") == 3
    assert set(bb.split_companies(["A", "B"], random.Random(0)).values()) == {"dev", "test"}


@pytest.fixture(scope="module")
def sample() -> tuple[list[Chunk], HybridIndex]:
    chunks = load_corpus(ROOT / "data" / "sample").chunks
    return chunks, HybridIndex.build(chunks, Settings())


@pytest.fixture(scope="module")
def items(sample: tuple[list[Chunk], HybridIndex]) -> list[BenchmarkItem]:
    chunks, index = sample
    return bb.build(chunks, index, per_company=12, seed=7)


def test_build_is_deterministic_and_well_formed(
    sample: tuple[list[Chunk], HybridIndex], items: list[BenchmarkItem]
) -> None:
    chunks, index = sample
    assert bb.build(chunks, index, per_company=12, seed=7) == items
    assert len({i.id for i in items}) == len(items)
    originals = [i for i in items if i.perturbation == "none"]
    assert len(originals) == 24  # 12 per company
    for it in items:
        assert it.source_chunk_id in it.context_chunk_ids
        assert 1 <= it.cited_sources[0] <= len(it.context_chunk_ids)
        assert (it.label == "supported") == (it.perturbation in ("none", "paraphrase"))
        if it.perturbation == "wrong_citation":
            assert it.claim == it.source_sentence
            assert it.context_chunk_ids[it.cited_sources[0] - 1] != it.source_chunk_id
        elif it.label == "hallucinated":
            assert it.claim != it.source_sentence
    # Two negatives per sentence, of different types.
    by_source: dict[str, list[str]] = {}
    for it in items:
        if it.label == "hallucinated":
            by_source.setdefault(it.id.rsplit("-", 1)[0], []).append(it.perturbation)
    assert all(len(v) == 2 and v[0] != v[1] for v in by_source.values())
    splits = {it.ticker: it.split for it in items}
    assert all(it.split == splits[it.ticker] for it in items)
    assert set(splits.values()) == {"dev", "test"}


def test_write_and_read_round_trip(items: list[BenchmarkItem], tmp_path: Path) -> None:
    path = tmp_path / "b.jsonl"
    bb.write(items, path)
    assert bb.read(path) == items
    assert "items from 24 sentences" in bb.summary(items)


# --- metrics ---------------------------------------------------------------------------------


def test_detector_metrics() -> None:
    m = ev.detector_metrics([1, 1, 0, 0], [1, 0, 1, 0], [0.9, 0.4, 0.6, 0.1])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == m["recall"] == m["f1"] == 0.5
    assert m["auroc"] == 0.75
    perfect = ev.detector_metrics([1, 0], [1, 0], [1.0, 0.0])
    assert perfect["f1"] == perfect["auroc"] == perfect["auprc"] == 1.0


def test_calibration_scores() -> None:
    assert ev.brier([1, 0], [1.0, 0.0]) == 0.0
    assert ev.calibration_error([1, 0], [1.0, 0.0]) == 0.0
    assert ev.calibration_error([1, 1, 0, 0], [0.5, 0.5, 0.5, 0.5]) == 0.0
    assert ev.calibration_error([0, 0], [0.9, 0.9]) == pytest.approx(0.9)


def test_number_match_baseline() -> None:
    chunk = _chunk("Fuel cost $1,245 million in 2024.")
    chunks = {chunk.id: chunk}

    def item(claim: str, label: str) -> BenchmarkItem:
        return BenchmarkItem(
            id=claim, split="test", ticker="NWRB", section="7", kind="prose", claim=claim,
            cited_sources=[1], label=label, perturbation="x", context_chunk_ids=[chunk.id],
            source_chunk_id=chunk.id, source_sentence=claim,
        )  # fmt: skip

    m = ev.number_match_baseline(
        [item("Fuel was $1,245 million in 2024.", "supported"),
         item("Fuel was $1,300 million in 2024.", "hallucinated")], chunks
    )  # fmt: skip
    assert m["f1"] == 1.0


# --- the whole evaluation and its report -------------------------------------------------------


def test_evaluate_writes_report_and_readme(
    sample: tuple[list[Chunk], HybridIndex], items: list[BenchmarkItem], tmp_path: Path
) -> None:
    chunks = {c.id: c for c in sample[0]}
    report = ev.evaluate(items, chunks, Settings(), backends=(), real_world=None, deberta=False)
    assert set(report["ablations"]) >= {name for name, _ in ev.ABLATIONS}
    assert "skipped" in report["ablations"]["+ LLM judge"]
    assert set(report["per_type"]) <= {"none", "paraphrase", *bb.NEGATIVE_TYPES}
    assert report["benchmark"]["test_items"] == sum(i.split == "test" for i in items)
    assert set(report["calibration"]["weights"]) == set(ev.FEATURES)
    assert "skipped" in report["real_world"]

    json_path, md_path = ev.write_report(report, tmp_path)
    md = md_path.read_text()
    for heading in ("## Detector", "## Recall per perturbation type", "## Weak spots",
                    "## Risk calibration", "## Real-world hand-labelled set"):  # fmt: skip
        assert heading in md
    for svg in tmp_path.glob("*.svg"):
        ET.fromstring(svg.read_text())  # well-formed
    assert json_path.exists()

    doc = tmp_path / "docs" / "ARCH.md"
    doc.parent.mkdir()
    doc.write_text(f"x\n{ev.SUMMARY_START}\n{ev.SUMMARY_END}\n")
    ev.update_summary(report, md_path.name, [doc, tmp_path / "missing.md"])
    summary = doc.read_text()
    assert "| Hallucination detector F1 (default / calibrated risk) |" in summary
    assert "not labelled yet" in summary and f"(../eval/reports/{md_path.name})" in summary

    findings = ev.render_findings(report)
    assert findings.startswith("- **Planted errors.** On planted errors the default checker")
    assert "**The numeric verifier does most of the work.**" in findings
    assert "Limits" not in findings  # no real-world labels, so nothing to qualify

    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n\n{ev.README_START}\nold\n{ev.README_END}\n\nrest\n")
    ev.update_readme("NEW TABLE", md_path.name, readme)
    text = readme.read_text()
    assert "NEW TABLE" in text and "old" not in text
    assert text.startswith("intro") and text.rstrip().endswith("rest")


def test_weak_spots_follow_the_numbers() -> None:
    report = {
        "per_type": {"none": {"n": 100, "flagged": 0.01}, "paraphrase": {"n": 50, "flagged": 0.2},
                     "number_change": {"n": 80, "flagged": 0.99},
                     "direction_flip": {"n": 10, "flagged": 0.5}},
        "real_world": {"metrics": {}},
        "ablations": {},
    }  # fmt: skip
    text = ev.render_weak_spots(report)
    assert "**paraphrase**: 20% falsely flagged" in text
    assert "**direction_flip**: 50% caught (only 10 examples)" in text
    assert "number_change" not in text and "**none**" not in text


def _report_with(rw: dict[str, Any]) -> dict[str, Any]:
    """The smallest report render_summary and render_findings accept."""
    m = ev.detector_metrics([1, 0], [1, 0], [0.9, 0.1])
    return {"ablations": {"numeric + NLI + citation (default)": m}, "real_world": rw,
            "calibration": {"test": m}, "per_type": {"none": {"flagged": 0.01, "n": 9},
            "paraphrase": {"flagged": 0.1, "n": 9}}, "speed": {"ms_per_claim": 1.0},
            "benchmark": {"test_items": 2, "test_companies": ["X"], "test_hallucinated": 1},
            "nli_backend": "lexical"}  # fmt: skip


def test_findings_lead_with_the_real_world_gap() -> None:
    rw = {
        "metrics": ev.detector_metrics([1, 1, 1, 0, 0], [1, 1, 0, 1, 0], [0.9] * 5),
        "n": 5,
        "hallucinated": 3,
        "verdicts_on_hallucinated": {"unverifiable": 2},
        "verdicts_on_supported": {"supported": 1, "contradicted": 1},
        "by_llm": {"o:a": {"n": 3, "hallucinated": 3}, "o:b": {"n": 2, "hallucinated": 0}},
    }
    text = ev.render_findings(_report_with(rw))
    assert text.startswith("- **The synthetic benchmark flatters the checker.**")
    assert "caught 2 of 3 hallucinations (67%)" in text
    assert "Of the 2 caught, 2 were *unverifiable* and 0 *contradicted*" in text
    assert "a hallucinated in 3 of 3 claims; b hallucinated in 0 of 2 claims." in text
    assert "**Limits.** The real-world labels are one person's judgement" in text


def test_real_world_with_no_hallucinations_reports_false_flags_not_f1() -> None:
    m = ev.detector_metrics([0, 0, 0, 0], [1, 0, 0, 0], [0.9, 0.1, 0.2, 0.1])
    rw = {"metrics": m, "n": 4, "hallucinated": 0}
    assert (
        ev.real_world_line(rw)
        == "4 claims, none labelled hallucinated: 25% of correct claims flagged by mistake"
    )
    text = ev.render_weak_spots({"per_type": {}, "real_world": rw, "ablations": {}})
    assert "25% of the 4 claims hand-labelled supported were flagged" in text
    assert "recall on real hallucinations is unmeasured" in text
    both = {"metrics": ev.detector_metrics([1, 0], [1, 0], [0.9, 0.1]), "n": 2, "hallucinated": 1}
    assert ev.real_world_line(both).startswith("2 claims: caught 1 of 1 hallucinated claims;")
    weak = ev.render_weak_spots({"per_type": {}, "real_world": both, "ablations": {}})
    assert "100% of real hallucinations caught (only 1 hallucinated claims" in weak
    summary = ev.render_summary(_report_with(both))
    assert "| Real LLM hallucinations caught (hand-labelled) | 1 of 1 (100%) |" in summary
    assert "| Correct real LLM claims flagged by mistake | 0% of 1 |" in summary
    rows = [{"llm": "a"}, {"llm": "a"}, {"llm": "b"}]
    assert ev.by_llm(rows, [1, 0, 0], [1, 1, 0]) == {
        "a": {"n": 2, "hallucinated": 1, "caught": 1, "supported": 1, "false_flags": 1},
        "b": {"n": 1, "hallucinated": 0, "caught": 0, "supported": 1, "false_flags": 0},
    }
    assert ev.real_world_line({"skipped": "x"}) == "not labelled yet"
    dev = {**rw, "split": "dev"}
    assert ev.real_world_line(dev).endswith("(dev set: checker fixes were found on it)")


# --- charts ------------------------------------------------------------------------------------


def test_charts_are_valid_svg() -> None:
    roc = charts.roc_chart_svg(
        {"a": {"fpr": [0, 0.5, 1], "tpr": [0, 0.9, 1]}, "b": {"fpr": [0, 1], "tpr": [0, 1]}},
        {"a": 0.9, "b": 0.5},
    )
    tree = ET.fromstring(roc)
    ns = "{http://www.w3.org/2000/svg}"
    assert len(tree.findall(f"{ns}polyline")) == 2
    assert "AUROC 0.900" in roc
    bars = charts.bar_chart_svg([("none", 0.01, 10), ("number_change", 0.95, 20)])
    assert len(ET.fromstring(bars).findall(f"{ns}path")) == 2
    assert "real sentence" in bars and "number change" in bars
