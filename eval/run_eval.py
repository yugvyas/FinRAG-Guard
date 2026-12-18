"""Evaluate the hallucination checker (and the RAG pipeline end to end) and write the report.

- Detector metrics on the benchmark's test split (eval/build_benchmark.py): precision, recall
  and F1 for the hallucinated class (a claim counts as flagged unless its verdict is
  "supported"), AUROC and AUPRC on the risk score, the verdict confusion matrix, and recall per
  perturbation type.
- Ablations by signal, and baselines: a raw NLI threshold and a number-string match.
- Risk calibration: a logistic regression on the dev split's features (dev companies only),
  applied to test; its weights are the interpretability table.
- End to end: the 50 retrieval questions through each LLM backend asked for (offline by
  default): faithfulness, flag rate, answer correctness, and latency per stage.
- The hand-labelled real-world set (eval/real_world.jsonl), when it exists.

    python eval/run_eval.py [--update-readme] [--backends offline,ollama] [--judge]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_benchmark import NEGATIVE_TYPES, SEED, read
from charts import bar_chart_svg, roc_chart_svg
from retrieval_eval import load_questions

from finrag.config import Settings, get_settings
from finrag.hallucination.checker import SIGNALS, Checker, RiskWeights, features
from finrag.hallucination.nli import DebertaNLI
from finrag.ingest.loader import read_chunks_jsonl
from finrag.schemas import BenchmarkItem, Chunk, Claim, ClaimResult, Verdict

log = logging.getLogger("run_eval")

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK = ROOT / "eval" / "benchmark.jsonl"
REAL_WORLD = ROOT / "eval" / "real_world.jsonl"
REPORTS = ROOT / "eval" / "reports"
README = ROOT / "README.md"
README_START = "<!-- checker-eval:start -->"
README_END = "<!-- checker-eval:end -->"
SUMMARY_START = "<!-- headline:start -->"
SUMMARY_END = "<!-- headline:end -->"
FINDINGS_START = "<!-- findings:start -->"
FINDINGS_END = "<!-- findings:end -->"
ARCHITECTURE = ROOT / "docs" / "ARCHITECTURE.md"
FULL = ("numeric", "nli", "citation")
ABLATIONS: list[tuple[str, tuple[str, ...]]] = [
    ("numeric only", ("numeric",)),
    ("NLI only (raw threshold baseline)", ("nli",)),
    ("numeric + NLI", ("numeric", "nli")),
    ("numeric + NLI + citation (default)", FULL),
]
FEATURES = list(RiskWeights().weights)


# --------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------


def detector_metrics(
    labels: Sequence[int], preds: Sequence[int], scores: Sequence[float]
) -> dict[str, float]:
    """1 = hallucinated. P/R/F1 from ``preds``, AUROC/AUPRC from ``scores``."""
    tp = sum(1 for y, p in zip(labels, preds, strict=True) if y and p)
    fp = sum(1 for y, p in zip(labels, preds, strict=True) if not y and p)
    fn = sum(1 for y, p in zip(labels, preds, strict=True) if y and not p)
    tn = len(labels) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    two_classes = 0 < sum(labels) < len(labels)
    return {
        "n": len(labels),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / len(labels) if labels else 0.0,
        "auroc": float(roc_auc_score(labels, scores)) if two_classes else float("nan"),
        "auprc": float(average_precision_score(labels, scores)) if two_classes else float("nan"),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }  # fmt: skip


def calibration_error(labels: Sequence[int], probs: Sequence[float], bins: int = 10) -> float:
    """Expected calibration error: |observed rate - mean risk|, weighted over risk bins."""
    total, err = len(labels), 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if idx:
            rate = sum(labels[i] for i in idx) / len(idx)
            mean = sum(probs[i] for i in idx) / len(idx)
            err += len(idx) / total * abs(rate - mean)
    return err


def brier(labels: Sequence[int], probs: Sequence[float]) -> float:
    return sum((p - y) ** 2 for y, p in zip(labels, probs, strict=True)) / max(len(labels), 1)


# --------------------------------------------------------------------------------------------
# Running the checker over the benchmark
# --------------------------------------------------------------------------------------------


@dataclass
class Run:
    name: str
    items: list[BenchmarkItem]
    results: list[ClaimResult]
    seconds: float

    def labels(self) -> list[int]:
        return [int(i.label == "hallucinated") for i in self.items]

    def preds(self) -> list[int]:
        return [int(r.verdict != Verdict.SUPPORTED) for r in self.results]

    def risks(self) -> list[float]:
        return [r.risk for r in self.results]


def run_checker(
    name: str, checker: Checker, items: Sequence[BenchmarkItem], chunks: dict[str, Chunk]
) -> Run:
    start = time.perf_counter()
    results = []
    for it in items:
        context = [chunks[c] for c in it.context_chunk_ids]
        claim = Claim(text=it.claim, cited_sources=it.cited_sources)
        results.append(checker.check_claims([claim], context).claims[0])
    return Run(name, list(items), results, time.perf_counter() - start)


def per_type(run: Run) -> dict[str, dict[str, float]]:
    """Share flagged per perturbation: recall for corruptions, false-flag rate for positives."""
    groups: dict[str, list[int]] = defaultdict(list)
    for it, p in zip(run.items, run.preds(), strict=True):
        groups[it.perturbation].append(p)
    return {t: {"n": len(v), "flagged": sum(v) / len(v)} for t, v in groups.items()}


def confusion(run: Run) -> dict[str, dict[str, int]]:
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for it, r in zip(run.items, run.results, strict=True):
        table[it.label][r.verdict.value] += 1
    return {label: dict(c) for label, c in table.items()}


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def number_match_baseline(
    items: Sequence[BenchmarkItem], chunks: dict[str, Chunk]
) -> dict[str, float]:
    """Flag a claim when any of its numbers (years aside) is missing, as written, from its
    context. Risk = share of numbers missing."""
    labels, preds, scores = [], [], []
    for it in items:
        context = " ".join(chunks[c].text for c in it.context_chunk_ids).replace(",", "")
        nums = [n.replace(",", "") for n in _NUMBER.findall(it.claim)]
        nums = [n for n in nums if not re.fullmatch(r"(19|20)\d\d", n)]
        missing = [n for n in nums if not re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", context)]
        labels.append(int(it.label == "hallucinated"))
        preds.append(int(bool(missing)))
        scores.append(len(missing) / len(nums) if nums else 0.0)
    return detector_metrics(labels, preds, scores)


# --------------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------------


def varying_features(run: Run) -> list[str]:
    """Features that vary on this run (a signal that wasn't run is constant 0)."""
    values = [features(r) for r in run.results]
    return [f for f in FEATURES if len({v[f] for v in values}) > 1]


def fit_calibrator(dev: Run) -> LogisticRegression:
    x = np.array([[features(r)[f] for f in FEATURES] for r in dev.results])
    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(x, dev.labels())
    return model


def calibrated(model: LogisticRegression, run: Run) -> list[float]:
    x = np.array([[features(r)[f] for f in FEATURES] for r in run.results])
    return [float(p) for p in model.predict_proba(x)[:, 1]]


# --------------------------------------------------------------------------------------------
# End to end and latency
# --------------------------------------------------------------------------------------------


def _correct(answer: str, evidence: Sequence[str]) -> bool:
    """The answer contains a gold phrase, or a distinctive (3+ digit) number from one."""
    if any(e.lower() in answer.lower() for e in evidence):
        return True
    nums = {
        n for e in evidence for n in re.findall(r"\d[\d,]*\.?\d*", e) if len(n.strip(",.")) >= 3
    }
    return any(n.strip(",.") in answer for n in nums)


def end_to_end(backend: str, settings: Settings) -> dict[str, Any]:
    from finrag.generation import NO_ANSWER
    from finrag.pipeline import Pipeline

    s = settings.model_copy(update={"llm_provider": backend})
    pipeline = Pipeline.from_settings(s)
    rows, stages = [], defaultdict(list)
    for q in load_questions():
        r = pipeline.ask(q.question)
        for stage, ms in r.timings_ms.items():
            stages[stage].append(ms)
        rows.append((r, _correct(r.answer, q.evidence)))
    answered = [(r, ok) for r, ok in rows if r.answer != NO_ANSWER]
    claims = [c for r, _ in answered for c in (r.report.claims if r.report else [])]
    supported = [c.verdict == Verdict.SUPPORTED for c in claims]
    faithfulness = statistics.mean(supported) if supported else float("nan")

    def pct(values: list[float], q: float) -> float:
        return float(np.percentile(values, q)) if values else float("nan")

    return {
        "backend": pipeline.llm.name,
        "questions": len(rows),
        "answered": len(answered),
        "correct": sum(ok for _, ok in rows),
        "claims": len(claims),
        "faithfulness": faithfulness,
        "contradicted": sum(c.verdict == Verdict.CONTRADICTED for c in claims),
        "flagged_answers": sum(bool(r.report and r.report.flagged) for r, _ in answered),
        "latency_ms": {k: {"p50": pct(v, 50), "p95": pct(v, 95)} for k, v in stages.items()},
    }  # fmt: skip


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def _f(x: float, digits: int = 3) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def _metric_row(name: str, m: dict[str, Any], note: str = "") -> str:
    if "skipped" in m:
        return f"| {name} | - | - | - | - | - | {m['skipped']} |"
    return (
        f"| {name} | {_f(m['precision'])} | {_f(m['recall'])} | {_f(m['f1'])} | "
        f"{_f(m['auroc'])} | {_f(m['auprc'])} | {note} |"
    )


def render_headline(report: dict[str, Any]) -> str:
    lines = [
        "| Detector (test split) | Precision | Recall | F1 | AUROC | AUPRC | Notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in report["ablations"].items():
        lines.append(_metric_row(name, m))
    cal = report["calibration"]["test"]
    lines.append(
        f"| default, calibrated risk >= 0.5 | {_f(cal['precision'])} | {_f(cal['recall'])} | "
        f"{_f(cal['f1'])} | {_f(cal['auroc'])} | {_f(cal['auprc'])} | fitted on dev companies |"
    )
    for name, m in report["baselines"].items():
        lines.append(_metric_row(name, m, "baseline"))
    return "\n".join(lines)


def render_per_type(report: dict[str, Any]) -> str:
    default = report["per_type"]
    lines = ["| Claim type | n | Flagged (default) | Flagged (numeric only) | Flagged (NLI only) |",
             "|---|---|---|---|---|"]  # fmt: skip
    order = ["none", "paraphrase", *NEGATIVE_TYPES]
    for t in order:
        if t not in default:
            continue
        what = " (false flags)" if t in ("none", "paraphrase") else ""
        cells = [_f(report["per_type_by_ablation"][a].get(t, {}).get("flagged", float("nan")))
                 for a in ("numeric only", "NLI only (raw threshold baseline)")]  # fmt: skip
        lines.append(f"| {t}{what} | {default[t]['n']} | {_f(default[t]['flagged'])} | "
                     f"{cells[0]} | {cells[1]} |")  # fmt: skip
    return "\n".join(lines)


# Why each claim type gets missed (or falsely flagged): printed only when the measured rate is
# weak, so the README never claims a weakness the numbers don't show, or hides one they do.
WHY = {
    "paraphrase": "the offline lexical NLI misses synonyms its small map doesn't cover "
    '("about" for "approximately", "totaled" for "was"). DeBERTa NLI follows such wording, '
    "but on this benchmark it flags more correct claims overall (see the Detector table)",
    "none": "a real sentence can clash with another context sentence the checker reads",
    "number_change": "a changed number sometimes equals another real figure in the context",
    "scale_swap": "a bare table cell with no units caption can be read at any scale",
    "period_swap": 'sentences that pair several years with several values ("in 2024 and '
    '2023 ... $754 million and $989 million") are not untangled, and a year inside a date '
    "can't always be tied to its number",
    "entity_swap": "a swapped line item whose label shares words with the original (or a "
    "metric name with no number tied to it) still looks related to the evidence",
    "direction_flip": "direction is only checked next to a number or by word overlap",
    "fabrication": "a made-up claim that happens to repeat real figures",
    "wrong_citation": "the same figure appears in the cited chunk too",
}
WEAK_RECALL, WEAK_FALSE_FLAGS = 0.9, 0.05


def real_world_false_flags(rw: dict[str, Any]) -> float:
    """Share of claims labelled supported that the checker did not call supported."""
    m = rw["metrics"]
    return m["fp"] / max(m["fp"] + m["tn"], 1)


def real_world_line(rw: dict[str, Any]) -> str:
    """The real-world result in one phrase. With no hallucinated labels there is nothing to
    catch, so F1 and recall are undefined and only false flags are reported."""
    if "skipped" in rw:
        return "not labelled yet"
    m, n = rw["metrics"], rw["n"]
    flags = f"{real_world_false_flags(rw):.0%} of correct claims flagged by mistake"
    where = " (dev set: checker fixes were found on it)" if rw.get("split") == "dev" else ""
    if "deberta" in rw:
        flags += f" ({real_world_false_flags(rw['deberta']):.0%} with DeBERTa NLI)"
    if not rw.get("hallucinated", m["tp"] + m["fn"]):
        return f"{n} claims, none labelled hallucinated: {flags}{where}"
    caught = f"caught {m['tp']} of {rw['hallucinated']} hallucinated claims"
    return f"{n} claims: {caught}; {flags}{where}"


def render_weak_spots(report: dict[str, Any]) -> str:
    lines = []
    for t, v in report["per_type"].items():
        positive = t in ("none", "paraphrase")
        weak = v["flagged"] > WEAK_FALSE_FLAGS if positive else v["flagged"] < WEAK_RECALL
        if weak:
            what = "falsely flagged" if positive else "caught"
            small = f" (only {v['n']} examples)" if v["n"] < 30 else ""
            why = WHY.get(t, "")
            why = f" {why[0].upper()}{why[1:]}." if why else ""
            lines.append(f"- **{t}**: {v['flagged']:.0%} {what}{small}.{why}")
    rw = report["real_world"]
    if "skipped" in rw:
        lines.append("- **Real LLM answers**: the hand-labelled set isn't labelled yet, so "
                     "synthetic-to-real transfer is unmeasured.")  # fmt: skip
    elif "n" in rw:
        if real_world_false_flags(rw) > WEAK_FALSE_FLAGS:
            lines.append(f"- **Real LLM answers**: {real_world_false_flags(rw):.0%} of the "
                         f"{rw['metrics']['fp'] + rw['metrics']['tn']} claims hand-labelled "
                         "supported were flagged. Real answers paraphrase, round and add "
                         "framing sentences that the synthetic benchmark lacks.")  # fmt: skip
        h = rw.get("hallucinated", 0)
        if not h:
            lines.append("- **Real LLM answers**: no claim was labelled hallucinated, so recall "
                         "on real hallucinations is unmeasured.")  # fmt: skip
        elif rw["metrics"]["recall"] < WEAK_RECALL or h < 30:
            small = f" (only {h} hallucinated claims, so this is rough)" if h < 30 else ""
            lines.append(f"- **Real LLM answers**: {rw['metrics']['recall']:.0%} of real "
                         f"hallucinations caught{small}.")  # fmt: skip
    for name, m in report["ablations"].items():
        if "skipped" in m:
            lines.append(f"- **{name}**: {m['skipped']}.")
    return "\n".join(lines) if lines else "- None below the thresholds."


def render_weights(report: dict[str, Any]) -> str:
    cal = report["calibration"]
    lines = ["| Feature | Hand-set weight | Fitted weight (dev) |", "|---|---|---|"]
    hand = RiskWeights()
    lines.append(f"| bias | {hand.bias:+.2f} | {cal['intercept']:+.2f} |")
    for f in FEATURES:
        fitted = f"{cal['weights'][f]:+.2f}" if f in cal["fitted"] else "- (signal not run)"
        lines.append(f"| {f} | {hand.weights[f]:+.2f} | {fitted} |")
    return "\n".join(lines)


def render_markdown(report: dict[str, Any], charts: dict[str, str]) -> str:
    b = report["benchmark"]
    cal = report["calibration"]
    out = [
        f"# Checker evaluation, {report['date']}",
        "",
        f"Benchmark: {b['items']} claims from {b['sentences']} filing sentences "
        f"(`eval/benchmark.jsonl`, seed {b['seed']}). Dev companies (calibration only): "
        f"{', '.join(b['dev_companies'])}. Test companies: {', '.join(b['test_companies'])} "
        f"({b['test_items']} claims, {b['test_hallucinated']} hallucinated). NLI backend: "
        f"{report['nli_backend']}.",
        "",
        "A claim counts as flagged unless its verdict is *supported*; AUROC and AUPRC use the "
        "risk score.",
        "",
        "## Detector",
        "",
        render_headline(report),
        "",
        f"![ROC curves]({charts['roc']})",
        "",
        "## Recall per perturbation type (test)",
        "",
        render_per_type(report),
        "",
        f"![Flag rate per claim type]({charts['per_type']})",
        "",
        "## Weak spots",
        "",
        f"Claim types caught below {WEAK_RECALL:.0%}, or supported ones flagged above "
        f"{WEAK_FALSE_FLAGS:.0%}:",
        "",
        render_weak_spots(report),
        "",
        "## Verdicts (default detector, test)",
        "",
        "| Label | supported | contradicted | unverifiable |",
        "|---|---|---|---|",
    ]
    for label, row in sorted(report["confusion"].items()):
        out.append(f"| {label} | {row.get('supported', 0)} | {row.get('contradicted', 0)} | "
                   f"{row.get('unverifiable', 0)} |")  # fmt: skip
    out += [
        "",
        "## Risk calibration",
        "",
        "Logistic regression on the dev companies' signal features; weights are per unit of "
        "each feature (all in [0, 1]).",
        "",
        render_weights(report),
        "",
        "| Risk score (test) | AUROC | Brier | ECE |",
        "|---|---|---|---|",
        f"| hand-set weights | {_f(cal['hand_test']['auroc'])} | {_f(cal['hand_test']['brier'])} | "
        f"{_f(cal['hand_test']['ece'])} |",
        f"| fitted on dev | {_f(cal['test']['auroc'])} | {_f(cal['test']['brier'])} | "
        f"{_f(cal['test']['ece'])} |",
        "",
        "## End to end (50 retrieval questions)",
        "",
        "| Backend | Answered | Correct | Claims | Faithfulness | Contradicted | Flagged answers | "
        "p50 / p95 retrieve ms | p50 / p95 generate ms | p50 / p95 check ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in report["end_to_end"]:
        if "skipped" in e:
            out.append(f"| {e['backend']} | {e['skipped']} | | | | | | | | |")
            continue
        lat = e["latency_ms"]

        def pp(stage: str, lat: dict[str, Any] = lat) -> str:
            v = lat.get(stage)
            return f"{v['p50']:.0f} / {v['p95']:.0f}" if v else "-"

        out.append(
            f"| {e['backend']} | {e['answered']}/{e['questions']} | "
            f"{e['correct']}/{e['questions']} | "
            f"{e['claims']} | {_f(e['faithfulness'])} | {e['contradicted']} | "
            f"{e['flagged_answers']} | {pp('retrieve')} | {pp('generate')} | {pp('check')} |"
        )
    rw = report["real_world"]
    out += ["", "## Real-world hand-labelled set", ""]
    if "skipped" in rw:
        out.append(rw["skipped"])
    else:
        sup = rw.get("verdicts_on_supported", {})
        out += [
            f"{rw['n']} claims from {', '.join(rw.get('llms', []))} answering "
            f"{rw.get('questions', '?')} of the eval questions, labelled by hand against the "
            f"sources each answer cited ({rw.get('hallucinated', 0)} hallucinated; "
            f"{rw.get('not_claims', 0)} marked not a claim and left out).",
            "",
            "These are the **dev** labels: the checker was fixed on misses found in them, so "
            "they flatter it. Claims labelled after that are the held-out test set and replace "
            "them here."
            if rw.get("split") == "dev"
            else f"These are the held-out **test** labels. {rw.get('dev_n', 0)} earlier dev "
            "labels, used to find checker fixes, are left out.",
            "",
            f"**{real_world_line(rw)}.**",
            "",
            "Checker verdicts on the claims labelled supported:",
            "",
            "| NLI | Flagged by mistake | supported | unverifiable | contradicted |",
            "|---|---|---|---|---|",
            *(
                f"| {name} | {real_world_false_flags(r):.0%} | "
                + " | ".join(
                    str(r["verdicts_on_supported"].get(v, 0))
                    for v in ("supported", "unverifiable", "contradicted")
                )
                + " |"
                for name, r in (
                    ("lexical (default)", {**rw, "verdicts_on_supported": sup}),
                    ("DeBERTa", rw.get("deberta")),
                )
                if r
            ),
        ]
        if len(rw.get("by_llm", {})) > 1:
            out += ["", "By answering model (default detector):", "",
                    "| LLM | Claims | Hallucinated | Caught | Correct claims flagged |",
                    "|---|---|---|---|---|"]  # fmt: skip
            for llm, d in rw["by_llm"].items():
                caught = f"{d['caught']} of {d['hallucinated']}" if d["hallucinated"] else "-"
                flagged = f"{d['false_flags']} of {d['supported']}"
                if d["supported"]:
                    flagged += f" ({d['false_flags'] / d['supported']:.0%})"
                out.append(f"| {llm} | {d['n']} | {d['hallucinated']} | {caught} | {flagged} |")
        if rw.get("hallucinated"):
            out += ["", f"With only {rw['hallucinated']} hallucinated claims these are rough; "
                    f"correct claims outnumber them {rw['n'] / rw['hallucinated'] - 1:.0f} "
                    "to 1, which keeps precision low.", "",
                    "| Detector | Precision | Recall | F1 | AUROC | AUPRC | Note |",
                    "|---|---|---|---|---|---|---|",
                    _metric_row("default detector", rw["metrics"]),
                    *([_metric_row("default, DeBERTa NLI", rw["deberta"]["metrics"])]
                      if "deberta" in rw else [])]  # fmt: skip
    out += ["", "## Checker speed", "",
            f"{report['speed']['ms_per_claim']:.1f} ms per claim on CPU over the benchmark "
            "(default detector, lexical NLI).", ""]  # fmt: skip
    return "\n".join(out)


def _replace_block(path: Path, start: str, end: str, body: str, heading: str) -> None:
    """Rewrite the text between ``start`` and ``end`` markers (append a section if missing)."""
    text = path.read_text(encoding="utf-8")
    block = f"{start}\n{body}\n{end}"
    if start in text:
        text = re.sub(re.escape(start) + r".*?" + re.escape(end), lambda _: block, text,
                      flags=re.S)  # fmt: skip
    else:
        text = text.rstrip() + f"\n\n## {heading}\n\n{block}\n"
    path.write_text(text, encoding="utf-8")


def update_readme(table: str, report_name: str, readme: Path = README) -> None:
    body = (
        f"{table}\n\n_Generated by `eval/run_eval.py` on the test companies of "
        f"`eval/benchmark.jsonl`; full report: [`eval/reports/{report_name}`]"
        f"(eval/reports/{report_name})._"
    )
    _replace_block(readme, README_START, README_END, body, "Hallucination checker evaluation")


def render_summary(report: dict[str, Any]) -> str:
    """The headline numbers, for the top of the README and docs/ARCHITECTURE.md."""
    default = report["ablations"]["numeric + NLI + citation (default)"]
    cal = report["calibration"]["test"]
    types = report["per_type"]
    numeric = [types[t] for t in ("number_change", "scale_swap", "period_swap") if t in types]
    caught = sum(t["flagged"] * t["n"] for t in numeric) / max(sum(t["n"] for t in numeric), 1)
    b = report["benchmark"]
    rw = report["real_world"]
    real = real_world_line(rw)
    rows = [
        ("Hallucination detector F1 (default / calibrated risk)",
         f"{_f(default['f1'])} / {_f(cal['f1'])}"),
        ("AUROC of the risk score (hand-set / calibrated)",
         f"{_f(default['auroc'])} / {_f(cal['auroc'])}"),
        ("Recall on numeric corruptions (number, scale, period)", f"{caught:.1%}"),
        ("Real sentences flagged by mistake", f"{types['none']['flagged']:.1%}"),
        ("Paraphrased sentences flagged by mistake", f"{types['paraphrase']['flagged']:.1%}"),
        ("Checker time per claim (CPU)", f"{report['speed']['ms_per_claim']:.1f} ms"),
    ]  # fmt: skip
    m, h = rw.get("metrics", {}), rw.get("hallucinated", 0)
    if h:
        deb = (
            f" ({real_world_false_flags(rw['deberta']):.0%} with DeBERTa NLI)"
            if ("deberta" in rw)
            else ""
        )
        rows += [
            ("Real LLM hallucinations caught (hand-labelled)",
             f"{m['tp']} of {h} ({m['recall']:.0%})"),
            ("Correct real LLM claims flagged by mistake",
             f"{real_world_false_flags(rw):.0%} of {m['fp'] + m['tn']}{deb}"),
        ]  # fmt: skip
    else:
        rows.append(("Hand-labelled answers from real LLMs", real))
    lines = ["| Result | Value |", "|---|---|", *(f"| {k} | {v} |" for k, v in rows)]
    lines.append(
        f"\n_Synthetic benchmark: {b['test_items']} claims from the "
        f"{len(b['test_companies'])} test companies ({b['test_hallucinated']} corrupted); "
        f"NLI backend: {report['nli_backend']}. Generated by `make eval`."
    )
    return "\n".join(lines)


def render_findings(report: dict[str, Any]) -> str:
    """What the numbers say, in sentences built from the report, so the prose can't drift
    from the tables. A finding whose numbers are missing is left out."""
    ab, types, rw = report["ablations"], report["per_type"], report["real_world"]
    default = ab["numeric + NLI + citation (default)"]
    out = []
    planted = (f"On planted errors the default checker catches {default['recall']:.0%} of "
               f"corrupted claims and wrongly flags {types['none']['flagged']:.1%} of unchanged "
               "sentences.")  # fmt: skip
    h = rw.get("hallucinated", 0)
    if h:
        m = rw["metrics"]
        gap = m["recall"] < default["recall"] - 0.05
        out.append(
            f"**{'The synthetic benchmark flatters the checker' if gap else 'Real answers'}.** "
            f"{planted} On real LLM answers, hand-labelled, it caught {m['tp']} of {h} "
            f"hallucinations ({m['recall']:.0%}) and wrongly flagged "
            f"{real_world_false_flags(rw):.0%} of correct claims"
            + (": real answers reword, round and add framing sentences that planted errors "
               "don't." if gap else ".")
        )  # fmt: skip
        v = rw.get("verdicts_on_hallucinated", {})
        un, co = v.get("unverifiable", 0), v.get("contradicted", 0)
        if un > co:
            out.append(
                f"**It catches real mistakes by missing support, not by finding a conflict.** "
                f"Of the {m['tp']} caught, {un} were *unverifiable* and {co} *contradicted*: "
                "the checker usually sees that a claim isn't backed by its sources rather than "
                "pointing at the figure that disagrees."
            )
    else:
        out.append(f"**Planted errors.** {planted}")
    num, nli = ab.get("numeric only", {}), ab.get("NLI only (raw threshold baseline)", {})
    both = ab.get("numeric + NLI", {})
    if "f1" in num and "f1" in nli and "recall" in both:
        lift = (default["recall"] - both["recall"]) * 100
        out.append(
            f"**The numeric verifier does most of the work.** On its own it reaches F1 "
            f"{_f(num['f1'])}, against {_f(nli['f1'])} for NLI alone; the citation check adds "
            f"{lift:.0f} points of recall by catching right facts cited to the wrong source."
        )
    deb, deb_rw = ab.get("default, DeBERTa NLI", {}), rw.get("deberta")
    if "f1" in deb and deb_rw:
        bench_better = deb["f1"] > default["f1"]
        real_better = real_world_false_flags(deb_rw) < real_world_false_flags(rw)
        dc = deb_rw["verdicts_on_supported"].get("contradicted", 0)
        lc = rw["verdicts_on_supported"].get("contradicted", 0)
        verdict = ("is better on both" if bench_better and real_better else
                   "helps on real answers but not on the benchmark" if real_better else
                   "helps on the benchmark but not on real answers" if bench_better else
                   "is worse on both")  # fmt: skip
        out.append(
            f"**DeBERTa NLI {verdict}.** Benchmark F1 {_f(deb['f1'])} against "
            f"{_f(default['f1'])}; on real answers it flags "
            f"{real_world_false_flags(deb_rw):.0%} of correct claims against "
            f"{real_world_false_flags(rw):.0%}"
            + (f" and catches {deb_rw['metrics']['tp']} hallucinations against "
               f"{rw['metrics']['tp']}" if h else "")
            + f", but calls {dc} correct claims contradicted against {lc}. "
            + ("It is the better choice when the `[ml]` extra is installed."
               if bench_better and real_better else
               "The offline lexical NLI stays the default.")
        )  # fmt: skip
    llms = rw.get("by_llm", {})
    if len(llms) > 1:
        parts = [f"{name.split(':', 1)[-1]} hallucinated in {d['hallucinated']} of {d['n']} "
                 "claims" for name, d in llms.items()]  # fmt: skip
        out.append(
            "**Which model answers matters.** Given the same questions and retrieved sources, "
            + "; ".join(parts)
            + "."
        )
    if "n" in rw:
        limits = ["the real-world labels are one person's judgement against the cited sources"]
        if "skipped" in ab.get("+ LLM judge", {}):
            limits.append("the LLM-judge signal has not been run")
        text = "; ".join(limits)
        out.append(f"**Limits.** {text[0].upper()}{text[1:]}.")
    return "\n".join(f"- {line}" for line in out)


def update_findings(report: dict[str, Any], report_name: str, readme: Path = README) -> None:
    body = (
        f"{render_findings(report)}\n\n_Generated by `eval/run_eval.py` from "
        f"[`eval/reports/{report_name}`](eval/reports/{report_name})._"
    )
    _replace_block(readme, FINDINGS_START, FINDINGS_END, body, "What the numbers say")


def update_summary(report: dict[str, Any], report_name: str, paths: Sequence[Path]) -> None:
    for path in paths:
        if not path.exists():
            continue
        prefix = "../" if path.parent != ROOT else ""
        body = render_summary(report) + (
            f" Full report: [`eval/reports/{report_name}`]({prefix}eval/reports/{report_name})._"
        )
        _replace_block(path, SUMMARY_START, SUMMARY_END, body, "Results")


# --------------------------------------------------------------------------------------------


def by_llm(
    labelled: Sequence[dict[str, Any]], ys: Sequence[int], preds: Sequence[int]
) -> dict[str, dict[str, int]]:
    """Per answering model: claims, hallucinated labels, how many of those were flagged,
    and how many correct claims were flagged by mistake."""
    out: dict[str, dict[str, int]] = {}
    for x, y, p in zip(labelled, ys, preds, strict=True):
        d = out.setdefault(x["llm"], {"n": 0, "hallucinated": 0, "caught": 0,
                                      "supported": 0, "false_flags": 0})  # fmt: skip
        d["n"] += 1
        d["hallucinated" if y else "supported"] += 1
        d["caught" if y else "false_flags"] += p
    return dict(sorted(out.items()))


def on_supported(results: Sequence[ClaimResult], ys: Sequence[int]) -> dict[str, int]:
    """Verdict counts over the claims labelled supported (y = 0)."""
    return {
        v.value: sum(r.verdict == v for r, y in zip(results, ys, strict=True) if not y)
        for v in Verdict
    }


def deberta_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("sentence_transformers") is not None


def evaluate(
    items: Sequence[BenchmarkItem],
    chunks: dict[str, Chunk],
    settings: Settings,
    *,
    backends: Sequence[str] = ("offline",),
    judge: bool = False,
    real_world: Path | None = REAL_WORLD,
    make_checker: Callable[..., Checker] | None = None,
    deberta: bool | None = None,
) -> dict[str, Any]:
    """``deberta`` adds the neural-NLI rows (default: when the ml extra is installed). Tests
    pass False: loading the model may need the network."""
    make = make_checker or (lambda signals: Checker(settings, signals=signals))
    if deberta is None:
        deberta = deberta_available()
    dev = [i for i in items if i.split == "dev"]
    test = [i for i in items if i.split == "test"]

    runs = {name: run_checker(name, make(signals), test, chunks) for name, signals in ABLATIONS}
    default = runs["numeric + NLI + citation (default)"]
    ablations: dict[str, dict[str, Any]] = {
        name: detector_metrics(r.labels(), r.preds(), r.risks()) for name, r in runs.items()
    }
    if judge:
        jc = Checker.from_settings(settings.model_copy(update={"use_llm_judge": True}))
        if jc.judge is None:
            ablations["+ LLM judge"] = {
                "skipped": "not run, needs FINRAG_LLM_PROVIDER other than offline"
            }
        else:
            r = run_checker("+ LLM judge", jc, test, chunks)
            ablations["+ LLM judge"] = detector_metrics(r.labels(), r.preds(), r.risks())
    else:
        ablations["+ LLM judge"] = {"skipped": "not run, needs --judge and an LLM provider"}
    if deberta:
        dc = Checker(settings, nli=DebertaNLI(settings.nli_model), signals=FULL)
        r = run_checker("default, DeBERTa NLI", dc, test, chunks)
        ablations["default, DeBERTa NLI"] = detector_metrics(r.labels(), r.preds(), r.risks())
    else:
        ablations["default, DeBERTa NLI"] = {
            "skipped": "not run, needs the ml extra (pip install -e '.[ml]')"
        }

    # Calibration: fit on dev, apply to test.
    dev_run = run_checker("dev", make(FULL), dev, chunks)
    model = fit_calibrator(dev_run)
    probs = calibrated(model, default)
    labels = default.labels()
    cal_test = detector_metrics(labels, [int(p >= 0.5) for p in probs], probs)
    cal_test.update(brier=brier(labels, probs), ece=calibration_error(labels, probs))
    hand = default.risks()
    hand_test = {"auroc": ablations["numeric + NLI + citation (default)"]["auroc"],
                 "brier": brier(labels, hand), "ece": calibration_error(labels, hand)}  # fmt: skip

    roc, roc_auc = {}, {}
    for name, scores in [("default (hand-set risk)", hand), ("default (calibrated risk)", probs),
                         ("NLI only", runs["NLI only (raw threshold baseline)"].risks()),
                         ("numeric only", runs["numeric only"].risks())]:  # fmt: skip
        fpr, tpr, _ = roc_curve(labels, scores)
        roc[name] = {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
        }
        roc_auc[name] = float(roc_auc_score(labels, scores))

    e2e = []
    for backend in backends:
        try:
            e2e.append(end_to_end(backend, settings))
        except Exception as exc:
            e2e.append({"backend": backend, "skipped": f"not run: {exc}"})

    rw: dict[str, Any] = {"skipped": (
        "Not labelled yet. `python eval/collect_real_claims.py --provider ollama` (and again "
        "with anthropic) writes `eval/real_world_unlabelled.jsonl`; label each claim and save it "
        "as `eval/real_world.jsonl`."
    )}  # fmt: skip
    if real_world and real_world.exists():
        labelled = [
            json.loads(line) for line in real_world.read_text().splitlines() if line.strip()
        ]
        # Labels made before a checker fix found on them are "dev"; the report uses the
        # held-out "test" labels once there are any. Rows from before splits existed are dev.
        has_test = any(x.get("split") == "test" for x in labelled)
        split = "test" if has_test else "dev"
        dev_n = sum(x.get("split", "dev") == "dev" and x.get("label") in ("supported",
                    "hallucinated") for x in labelled)  # fmt: skip
        labelled = [x for x in labelled if x.get("split", "dev") == split]
        not_claims = sum(x.get("label") == "n/a" for x in labelled)
        labelled = [x for x in labelled if x.get("label") in ("supported", "hallucinated")]
        if labelled:
            ck = make(FULL)
            results = [ck.check_claims([Claim(text=x["claim"], cited_sources=x["cited_sources"])],
                                       [chunks[c] for c in x["context_chunk_ids"]]).claims[0]
                       for x in labelled]  # fmt: skip
            ys = [int(x["label"] == "hallucinated") for x in labelled]
            preds = [int(r.verdict != Verdict.SUPPORTED) for r in results]
            rw = {"metrics": detector_metrics(ys, preds, [r.risk for r in results]),
                  "n": len(labelled), "hallucinated": sum(ys), "not_claims": not_claims,
                  "split": split, "dev_n": dev_n,
                  "llms": sorted({x["llm"] for x in labelled}),
                  "questions": len({x["question_id"] for x in labelled}),
                  "verdicts": {v.value: sum(r.verdict == v for r in results) for v in Verdict},
                  "verdicts_on_supported": on_supported(results, ys),
                  "verdicts_on_hallucinated": on_supported(results, [1 - y for y in ys]),
                  "by_llm": by_llm(labelled, ys, preds)}  # fmt: skip
            # The same claims with the neural NLI, when the ml extra is installed.
            if deberta:
                dk = Checker(settings, nli=DebertaNLI(settings.nli_model), signals=FULL)
                dres = [dk.check_claims([Claim(text=x["claim"],
                                               cited_sources=x["cited_sources"])],
                                        [chunks[c] for c in x["context_chunk_ids"]]).claims[0]
                        for x in labelled]  # fmt: skip
                dpreds = [int(r.verdict != Verdict.SUPPORTED) for r in dres]
                rw["deberta"] = {
                    "metrics": detector_metrics(ys, dpreds, [r.risk for r in dres]),
                    "verdicts_on_supported": on_supported(dres, ys),
                }

    return {
        "date": date.today().isoformat(),
        "nli_backend": settings.nli_backend,
        "benchmark": {
            "items": len(items),
            "sentences": len({i.source_chunk_id + i.source_sentence for i in items}),
            "seed": SEED,
            "dev_companies": sorted({i.ticker for i in dev}),
            "test_companies": sorted({i.ticker for i in test}),
            "test_items": len(test),
            "test_hallucinated": sum(i.label == "hallucinated" for i in test),
        },
        "ablations": ablations,
        "baselines": {"number-string match": number_match_baseline(test, chunks)},
        "per_type": per_type(default),
        "per_type_by_ablation": {name: per_type(r) for name, r in runs.items()},
        "confusion": confusion(default),
        "calibration": {
            "intercept": float(model.intercept_[0]),
            "weights": {f: float(w) for f, w in zip(FEATURES, model.coef_[0], strict=True)},
            "fitted": varying_features(dev_run),
            "test": cal_test,
            "hand_test": hand_test,
        },
        "roc": roc,
        "roc_auc": roc_auc,
        "end_to_end": e2e,
        "real_world": rw,
        "speed": {"ms_per_claim": 1000 * default.seconds / max(len(test), 1)},
        "signals": list(SIGNALS),
    }


def write_report(report: dict[str, Any], out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    stem = f"checker_{report['date']}"
    roc_name, bars_name = f"{stem}_roc.svg", f"{stem}_per_type.svg"
    aucs = {name: report["roc_auc"][name] for name in report["roc"]}
    (out / roc_name).write_text(roc_chart_svg(report["roc"], aucs), encoding="utf-8")
    order = ["none", "paraphrase", *NEGATIVE_TYPES]
    bars = [(t, report["per_type"][t]["flagged"], report["per_type"][t]["n"])
            for t in order if t in report["per_type"]]  # fmt: skip
    (out / bars_name).write_text(bar_chart_svg(bars), encoding="utf-8")
    json_path, md_path = out / f"{stem}.json", out / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(
        render_markdown(report, {"roc": roc_name, "per_type": bars_name}), encoding="utf-8"
    )
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--index", type=Path, help="index directory (default: FINRAG_INDEX_DIR)")
    parser.add_argument("--out", type=Path, default=REPORTS)
    parser.add_argument("--backends", default="offline",
                        help="comma-separated LLM providers for the end-to-end run")  # fmt: skip
    parser.add_argument("--judge", action="store_true", help="also run the LLM-judge ablation")
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()
    index_dir = Path(args.index or settings.index_dir)
    try:
        items = read(args.benchmark)
        chunks = {c.id: c for c in read_chunks_jsonl(index_dir / "chunks.jsonl")}
    except FileNotFoundError as exc:
        print(f"error: {exc} (run eval/build_benchmark.py after `finrag index`)", file=sys.stderr)
        return 1
    if args.index:
        settings = settings.model_copy(update={"index_dir": index_dir})
    report = evaluate(items, chunks, settings, backends=args.backends.split(","), judge=args.judge)
    _, md_path = write_report(report, args.out)
    print(render_headline(report))
    print()
    print(render_per_type(report))
    print(f"\n→ {md_path.relative_to(ROOT) if md_path.is_relative_to(ROOT) else md_path}")
    if args.update_readme:
        update_readme(
            "\n\n".join([render_headline(report), render_per_type(report),
                         "Weak spots:\n\n" + render_weak_spots(report)]),
            md_path.name,
        )  # fmt: skip
        update_summary(report, md_path.name, [README, ARCHITECTURE])
        update_findings(report, md_path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
