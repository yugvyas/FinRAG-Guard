"""Signal B: natural-language inference between evidence (premise) and claim (hypothesis).

``DebertaNLI`` runs a DeBERTa-v3 cross-encoder (needs the ``[ml]`` extra). ``LexicalNLI`` is
the offline fallback: content-word coverage, a negation mismatch, a direction mismatch
("increased" vs "decreased") and missing named entities.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence
from typing import Any, Protocol

from finrag.config import Settings
from finrag.text import FINANCE_ABBREVIATIONS, STOPWORDS, expand_abbreviations, stem, tokenize

log = logging.getLogger(__name__)

Scores = tuple[float, float]  # (P(entail), P(contradict))


class NLIScorer(Protocol):
    name: str

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[Scores]:
        """(premise, hypothesis) pairs → (P(entail), P(contradict)) each."""
        ...


def best_scores(nli: NLIScorer, evidence: Sequence[str], claim: str) -> Scores:
    """Max over the evidence sentences, and over the top two joined for claims that need both."""
    if not evidence:
        return 0.0, 0.0
    premises = list(evidence)
    if len(evidence) >= 2:
        premises.append(f"{evidence[0]} {evidence[1]}")
    scores = nli.score([(p, claim) for p in premises])
    return max(s[0] for s in scores), max(s[1] for s in scores)


# --------------------------------------------------------------------------------------------
# Lexical fallback
# --------------------------------------------------------------------------------------------

_NEGATIONS = {"not", "no", "never", "neither", "nor", "none", "without", "cannot", "n't"}
_UP = {stem(w) for w in ("increase", "increased", "rose", "rise", "grew", "grow", "growth",
                         "higher", "gain", "gained", "improved", "expanded", "up")}  # fmt: skip
_DOWN = {stem(w) for w in ("decrease", "decreased", "declined", "decline", "fell", "fall",
                           "dropped", "lower", "reduced", "contracted", "down")}  # fmt: skip
# Capitalised words that start sentences or name generic things, not entities.
_COMMON_CAPS = {
    "the", "a", "an", "in", "on", "our", "we", "its", "this", "for", "net", "total", "fiscal",
    "during", "as", "of", "and", "at", "by", "item", "company", "revenue", "income", "operating",
    "gross", "diluted", "basic", "cost", "costs", "sales",
}  # fmt: skip
_CAPITALISED = re.compile(r"\b[A-Z][A-Za-z&\-]+")


def _canonical(tok: str) -> str:
    if tok in _UP:
        return "+direction"
    if tok in _DOWN:
        return "-direction"
    return tok


# Words about *when*: the numeric verifier's period check covers them.
_WHEN = {"fiscal", "year", "fy", "ended", "end"}
# Auxiliaries and modals carry no content ("does not pay" vs "pays").
_AUX = {stem(w) for w in ("do", "does", "did", "can", "could", "may", "might", "shall",
                          "should", "must")}  # fmt: skip
_ABBREVIATIONS = {stem(k) for k in FINANCE_ABBREVIATIONS} | set(FINANCE_ABBREVIATIONS)


# Stop words are listed unstemmed; "were" stems to "wer", so check the stems too.
_STOP = set(STOPWORDS) | {stem(w) for w in STOPWORDS}
# Scale words belong to the numbers, which are dropped: a table row never prints "million".
_SCALE_WORDS = {stem(w) for w in ("thousand", "million", "billion", "trillion")}


def _content(text: str) -> set[str]:
    """Stemmed content words, direction verbs collapsed, numbers dropped (Signal A has them).
    Abbreviations are spelled out: "EPS" counts as "earnings per share"."""
    return {
        _canonical(t)
        for t in tokenize(expand_abbreviations(text), stem_words=True)
        if not t[0].isdigit()
        and (t in _UP or t in _DOWN or t not in _STOP)
        and t not in _SCALE_WORDS
        and t not in _NEGATIONS
        and t not in _WHEN
        and t not in _AUX
        and t not in _ABBREVIATIONS
    }


def _negated(text: str) -> bool:
    lowered = text.lower().replace("n't", " n't")
    return any(w in _NEGATIONS for w in re.findall(r"[a-z']+", lowered))


def _direction(terms: set[str]) -> int:
    up, down = "+direction" in terms, "-direction" in terms
    return (1 if up else 0) - (1 if down else 0)


def _entities(text: str) -> dict[str, str]:
    """Stemmed capitalised names → the name in lower case ("JPMorganChase's" → "jpmorganchase").
    "FY" in "FY2025" is a period, not a name."""
    names = (w.lower().removesuffix("'s") for w in _CAPITALISED.findall(text))
    return {
        stem(w): w
        for w in names
        if w not in _COMMON_CAPS and w not in FINANCE_ABBREVIATIONS and w not in _WHEN
    }


def _respelled_entities(hypothesis: str, premise: str) -> set[str]:
    """Names the premise has spelled differently: one word in one, several in the other
    ("JPMorganChase" / "JPMORGAN CHASE & CO"). Five letters or more, so no chance hits."""
    squashed = re.sub(r"[^a-z]", "", premise.lower())
    return {s for s, name in _entities(hypothesis).items() if len(name) >= 5 and name in squashed}


def _missing_entities(hypothesis: str, premise: str) -> set[str]:
    """Names in the hypothesis the premise never mentions, in any spelling."""
    words = set(tokenize(premise, stem_words=True))
    return set(_entities(hypothesis)) - words - _respelled_entities(hypothesis, premise)


class LexicalNLI:
    """Offline NLI from word overlap. Rough, fast and deterministic.

    - entail = coverage², where coverage is the share of the claim's content words found in the
      evidence (squared so a claim with a swapped word scores well below one with none);
    - a negation or direction mismatch turns that same coverage² into contradiction;
    - a named entity in the claim that the evidence never mentions halves entailment and adds
      half of it as contradiction (an entity swap: "Wearables" for "Services").
    """

    name = "lexical"

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[Scores]:
        return [self._one(p, h) for p, h in pairs]

    def _one(self, premise: str, hypothesis: str) -> Scores:
        h, p = _content(hypothesis), _content(premise)
        if not h:
            return 0.0, 0.0
        direction_h, direction_p = _direction(h), _direction(p)
        flipped = direction_h != 0 and direction_p == -direction_h
        # A flipped direction shouldn't count as missing words as well.
        h_cmp = {t for t in h if not (flipped and t.endswith("direction"))}
        covered = h_cmp & (p | _respelled_entities(hypothesis, premise))
        coverage = len(covered) / len(h_cmp) if h_cmp else 0.0
        # Squared, so a contradiction needs text that is mostly about the same thing.
        entail = coverage**2
        # A claim of one or two content words ("Fuel: 455") shares them with many unrelated
        # sentences, so its contradictions count for less.
        contradict_base = entail * min(1.0, len(h_cmp) / 3)
        contradict = 0.0
        missing = _missing_entities(hypothesis, premise)
        if missing:
            entail *= 0.5
            contradict = 0.5 * contradict_base
        if _negated(hypothesis) != _negated(premise) or flipped:
            contradict = max(contradict, contradict_base)
            entail *= 0.2
        return round(entail, 4), round(contradict, 4)


# --------------------------------------------------------------------------------------------
# DeBERTa cross-encoder
# --------------------------------------------------------------------------------------------


class DebertaNLI:
    """A sentence-transformers NLI cross-encoder, e.g. ``cross-encoder/nli-deberta-v3-small``.

    Scores are cached per (premise, hypothesis), so re-checking the same answer is free.
    """

    def __init__(self, model_name: str, model: Any = None, batch_size: int = 16) -> None:
        self.name = f"deberta:{model_name}"
        self.model_name = model_name
        self._model = model
        self.batch_size = batch_size
        self._cache: dict[tuple[str, str], Scores] = {}

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:  # pragma: no cover - depends on the [ml] extra
                raise RuntimeError(
                    "FINRAG_NLI_BACKEND=deberta needs the ml extra: pip install -e '.[ml]'"
                ) from exc
            self._model = CrossEncoder(self.model_name)
        return self._model

    def _labels(self, model: Any) -> tuple[int, int]:
        """Indexes of the entailment and contradiction logits, from the model's config."""
        config = getattr(getattr(model, "model", None), "config", None)
        id2label = getattr(config, "id2label", None) or {0: "contradiction", 1: "entailment",
                                                          2: "neutral"}  # fmt: skip
        names = {int(i): str(lbl).lower() for i, lbl in id2label.items()}
        entail = next(i for i, n in names.items() if n.startswith("entail"))
        contra = next(i for i, n in names.items() if n.startswith("contra"))
        return entail, contra

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[Scores]:
        todo = [p for p in dict.fromkeys(pairs) if p not in self._cache]
        if todo:
            model = self._load()
            entail_i, contra_i = self._labels(model)
            logits = model.predict(list(todo), batch_size=self.batch_size)
            for pair, row in zip(todo, logits, strict=True):
                values = [float(v) for v in row]
                top = max(values)
                exps = [math.exp(v - top) for v in values]
                total = sum(exps)
                self._cache[pair] = (exps[entail_i] / total, exps[contra_i] / total)
        return [self._cache[p] for p in pairs]


def make_nli(settings: Settings) -> NLIScorer:
    if settings.nli_backend == "deberta":
        return DebertaNLI(settings.nli_model)
    return LexicalNLI()
