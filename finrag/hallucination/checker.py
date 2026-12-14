"""The checker: claims → evidence → four signals → a verdict and a 0-1 risk per claim.

Verdict rules (docs/PLAN.md, "Aggregation"):

- **contradicted**: a numeric mismatch, a direction or period mismatch, P(contradict) at or above
  ``contradict_threshold``, or an LLM judge that says so with a quote found in the context;
- **supported**: every number matches, P(entail) at or above ``entail_threshold`` (or a judge
  that says so with a verified quote), and the claim's citation is not wrong;
- **unverifiable**: anything else.

Risk is a logistic function of the signals with readable hand-set weights (``RiskWeights``);
Phase 5 fits the same features on the benchmark's dev split.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from finrag.config import Settings, get_settings
from finrag.hallucination.claims import decompose, extract_claims
from finrag.hallucination.evidence import (
    ContextItem,
    SentenceBM25,
    align,
    as_chunks,
    context_sentences,
)
from finrag.hallucination.judge import LLMJudge
from finrag.hallucination.nli import NLIScorer, make_nli
from finrag.hallucination.numeric import verify
from finrag.llm.providers import LLM, make_llm
from finrag.retrieval.router import company_aliases
from finrag.schemas import (
    CheckReport,
    Claim,
    ClaimResult,
    ContextSentence,
    Evidence,
    NumericReport,
    NumericStatus,
    Verdict,
)
from finrag.text import tokenize

log = logging.getLogger(__name__)

SIGNALS = ("numeric", "nli", "citation", "judge")
_SUPPORT_FLOOR = 0.5  # below this nothing supports the claim, so its citation can't be judged
_CITATION_SLACK = 0.1  # the cited source may support it slightly less well than the best one
_EXACT_SUPPORT = 0.95  # P(entail) this high means some sentence states the claim


@dataclass(frozen=True)
class RiskWeights:
    """risk = sigmoid(bias + sum of weight * feature), features in [0, 1] (see :func:`features`)."""

    bias: float = -2.5
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "numeric_mismatch": 4.0,
            "direction_or_period": 3.0,
            "nli_contradict": 3.0,
            "nli_not_entailed": 2.5,
            "numbers_absent": 1.5,
            "citation_bad": 2.5,
            "judge_contradicted": 2.0,
            "judge_supported": -1.5,
        }
    )

    def risk(self, feats: dict[str, float]) -> float:
        z = self.bias + sum(w * feats.get(name, 0.0) for name, w in self.weights.items())
        return 1.0 / (1.0 + math.exp(-z))


def features(r: ClaimResult) -> dict[str, float]:
    """The risk model's inputs, read back from a claim result (so Phase 5 can refit them)."""
    statuses = [c.status for c in r.numeric]
    return {
        "numeric_mismatch": float(NumericStatus.MISMATCH in statuses),
        "direction_or_period": float(r.direction_mismatch or r.period_mismatch),
        "nli_contradict": r.nli_contradict or 0.0,
        "nli_not_entailed": 1.0 - r.nli_entail if r.nli_entail is not None else 0.0,
        "numbers_absent": (
            statuses.count(NumericStatus.ABSENT) / len(statuses) if statuses else 0.0
        ),
        "citation_bad": float(r.citation_ok is False),
        "judge_contradicted": float(r.judge_verdict == Verdict.CONTRADICTED),
        "judge_supported": float(r.judge_verdict == Verdict.SUPPORTED),
    }


def _name_terms(sentences: Sequence[ContextSentence]) -> frozenset[str]:
    """Stemmed company names and tickers: they say who, not what."""
    terms: set[str] = set()
    for s in {(x.company, x.ticker) for x in sentences}:
        company, ticker = s
        for alias in company_aliases(company)[-1:]:
            terms.update(tokenize(alias, stem_words=True))
        if ticker:
            terms.update(tokenize(ticker, stem_words=True))
    return frozenset(terms)


class Checker:
    """Audits ``(answer, context chunks)``; the chunks are numbered [1], [2], ... in order."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        nli: NLIScorer | None = None,
        judge: LLMJudge | None = None,
        decomposer: LLM | None = None,
        signals: Collection[str] = SIGNALS,
        weights: RiskWeights | None = None,
    ) -> None:
        unknown = set(signals) - set(SIGNALS)
        if unknown:
            raise ValueError(f"Unknown signals: {sorted(unknown)}; choose from {SIGNALS}")
        self.settings = settings or get_settings()
        self.nli = nli or make_nli(self.settings)
        self.judge = judge
        self.decomposer = decomposer
        self.signals = frozenset(signals)
        self.weights = weights or RiskWeights()

    @classmethod
    def from_settings(cls, settings: Settings | None = None, llm: LLM | None = None) -> Checker:
        """NLI backend from FINRAG_NLI_BACKEND; the judge and claim decomposition use ``llm``
        (or FINRAG_LLM_PROVIDER) when enabled, never the offline extractive answerer."""
        s = settings or get_settings()
        needs_llm = s.use_llm_judge or s.claim_decomposition
        if (
            needs_llm
            and s.llm_provider == "offline"
            and (llm is None or llm.name.startswith("offline"))
        ):
            log.warning("The LLM judge and claim decomposition need an LLM provider; skipping them")
            needs_llm = False
        model = (llm or make_llm(s)) if needs_llm else None
        return cls(
            s,
            judge=LLMJudge(model) if model and s.use_llm_judge else None,
            decomposer=model if s.claim_decomposition else None,
        )

    # ----------------------------------------------------------------------------------------

    def check(self, answer: str, context: Sequence[ContextItem]) -> CheckReport:
        claims = extract_claims(answer)
        if self.decomposer is not None:
            claims = decompose(claims, self.decomposer)
        return self.check_claims(claims, context)

    def check_claims(self, claims: Sequence[Claim], context: Sequence[ContextItem]) -> CheckReport:
        chunks = as_chunks(context)
        sentences = context_sentences(chunks)
        bm25 = SentenceBM25(sentences)
        names = _name_terms(sentences)
        results = [self._check_claim(c, chunks, sentences, bm25, names) for c in claims]
        return CheckReport(claims=results, risk_threshold=self.settings.risk_threshold)

    def _check_claim(
        self,
        claim: Claim,
        chunks: Sequence[ContextItem],
        sentences: list[ContextSentence],
        bm25: SentenceBM25,
        names: frozenset[str],
    ) -> ClaimResult:
        s = self.settings
        aligned = align(claim.text, bm25, claim.cited_sources, s.evidence_top_k)
        evidence = [
            Evidence(
                chunk_id=sentences[i].chunk_id,
                source_index=sentences[i].source_index,
                text=sentences[i].text,
                score=round(score, 4),
            )
            for i, score in aligned
        ]
        reasons: list[str] = []

        numeric = NumericReport()
        if "numeric" in self.signals:
            numeric = verify(claim.text, sentences, rel_tol=s.numeric_rel_tol, ignore=names)
            reasons.extend(numeric.reasons)

        # NLI on each aligned sentence (and the top two joined).
        entail = contradict = None
        per_sentence: dict[int, float] = {}
        if "nli" in self.signals and aligned:
            premises = [sentences[i].premise for i, _ in aligned]
            pairs = [(p, claim.text) for p in premises]
            if len(premises) >= 2:
                pairs.append((f"{premises[0]} {sentences[aligned[1][0]].text}", claim.text))
            scores = self.nli.score(pairs)
            per_sentence = {i: scores[k][0] for k, (i, _) in enumerate(aligned)}
            entail = max(e for e, _ in scores)
            contradict = max(c for _, c in scores)
            if entail >= _EXACT_SUPPORT:
                # Evidence that states the claim outright outweighs a clash with another
                # sentence (or with the joined pair): take the contradiction from it alone.
                contradict = min(c for e, c in scores if e >= _EXACT_SUPPORT)
            reasons.append(f"nli: entail {entail:.2f}, contradict {contradict:.2f}")
        elif "nli" in self.signals:
            entail, contradict = 0.0, 0.0
            reasons.append("nli: no evidence sentence shares words with the claim")

        citation_ok = None
        if "citation" in self.signals:
            citation_ok, why = self._citation(
                claim, sentences, aligned, per_sentence, numeric, s, names
            )
            if why:
                reasons.append(why)

        judged = None
        if "judge" in self.signals and self.judge is not None:
            judged = self.judge.judge(claim.text, chunks)
            if judged is not None:
                reasons.append(f"judge: {judged.verdict.value} ({judged.reason})")

        result = ClaimResult(
            claim=claim.text,
            cited_sources=claim.cited_sources,
            sentence=claim.sentence,
            verdict=Verdict.UNVERIFIABLE,
            risk=0.0,
            evidence=evidence,
            numeric=numeric.checks,
            direction_mismatch=numeric.direction_mismatch,
            period_mismatch=numeric.period_mismatch,
            nli_entail=None if entail is None else round(entail, 4),
            nli_contradict=None if contradict is None else round(contradict, 4),
            citation_ok=citation_ok,
            judge_verdict=judged.verdict if judged else None,
            judge_reason=judged.reason if judged else None,
            reasons=reasons,
        )
        verdict = self._verdict(result, numeric)
        risk = self.weights.risk(features(result))
        return result.model_copy(update={"verdict": verdict, "risk": round(risk, 4)})

    def _citation(
        self,
        claim: Claim,
        sentences: list[ContextSentence],
        aligned: list[tuple[int, float]],
        entail_by_sentence: dict[int, float],
        numeric: NumericReport,
        s: Settings,
        names: frozenset[str],
    ) -> tuple[bool | None, str | None]:
        """Does a cited chunk hold (about) the best support for the claim?"""
        n_sources = max((x.source_index for x in sentences), default=0)
        if not claim.cited_sources:
            return False, "citation: the claim cites no source"
        missing = [n for n in claim.cited_sources if not 1 <= n <= n_sources]
        if missing:
            return False, f"citation: cites {missing}, which are not among the {n_sources} sources"
        quantities = len(numeric.checks)
        candidates = {i for i, _ in aligned} | {
            i
            for i, x in enumerate(sentences)
            if any(c.evidence_text == x.text for c in numeric.checks)
        }

        def support(i: int) -> float:
            # A claim with numbers is supported only where its numbers are: a sentence that
            # shares its words but not its figures doesn't count.
            if quantities:
                found = verify(claim.text, [sentences[i]], rel_tol=s.numeric_rel_tol, ignore=names)
                return sum(c.status == NumericStatus.MATCH for c in found.checks) / quantities
            return entail_by_sentence.get(i, 0.0)

        scored = {i: support(i) for i in candidates}
        best = max(scored.values(), default=0.0)
        if best < _SUPPORT_FLOOR:
            return None, None
        cited = [v for i, v in scored.items() if sentences[i].source_index in claim.cited_sources]
        if cited and max(cited) >= best - _CITATION_SLACK:
            return True, None
        where = sorted({sentences[i].source_index for i, v in scored.items() if v == best})
        return False, f"citation: cites {claim.cited_sources} but the support is in {where}"

    def _verdict(self, r: ClaimResult, numeric: NumericReport) -> Verdict:
        s = self.settings
        judge_found = r.judge_verdict is not None and r.judge_verdict != Verdict.UNVERIFIABLE
        if (
            numeric.has_mismatch
            or r.direction_mismatch
            or r.period_mismatch
            or (r.nli_contradict or 0.0) >= s.contradict_threshold
            or (judge_found and r.judge_verdict == Verdict.CONTRADICTED)
        ):
            return Verdict.CONTRADICTED
        entailed = (r.nli_entail or 0.0) >= s.entail_threshold
        judged = judge_found and r.judge_verdict == Verdict.SUPPORTED
        if "nli" not in self.signals and not judged:
            # Numbers alone can support a claim only if it has some.
            entailed = "numeric" in self.signals and bool(numeric.checks)
        numbers_ok = "numeric" not in self.signals or numeric.all_match
        if numbers_ok and (entailed or judged) and r.citation_ok is not False:
            return Verdict.SUPPORTED
        return Verdict.UNVERIFIABLE
