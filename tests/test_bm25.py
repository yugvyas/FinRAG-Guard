from __future__ import annotations

import math

import numpy as np
import pytest

from finrag.retrieval.bm25 import BM25, analyze

DOCS = [
    "Net income rose to 93,736 million in fiscal 2024.",
    "Income from net sales of services rose sharply.",
    "The weather was pleasant and nothing else happened.",
]


def _expected_unigram_score(query_term: str, docs: list[str], doc: int, k1=1.5, b=0.75) -> float:
    """Textbook BM25 for one query term, computed the slow way."""
    tokenized = [analyze(d) for d in docs]
    lens = [len(t) for t in tokenized]
    avgdl = sum(lens) / len(lens)
    df = sum(query_term in t for t in tokenized)
    idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
    tf = tokenized[doc].count(query_term)
    # Document length in BM25 counts unigrams + bigrams here, matching the vectoriser.
    total_terms = [len(t) + max(len(t) - 1, 0) for t in tokenized]
    avg_terms = sum(total_terms) / len(total_terms)
    denom = tf + k1 * (1 - b + b * total_terms[doc] / avg_terms)
    assert avgdl > 0
    return idf * tf * (k1 + 1) / denom


def test_scores_match_the_bm25_formula() -> None:
    bm25 = BM25().fit(DOCS)
    scores = bm25.scores("weather")
    assert scores[2] == pytest.approx(_expected_unigram_score("weather", DOCS, 2), rel=1e-5)
    assert scores[0] == scores[1] == 0.0


def test_bigrams_reward_exact_phrases() -> None:
    scores = BM25().fit(DOCS).scores("net income")
    # Both documents contain "net" and "income"; only the first has the phrase "net income".
    assert scores[0] > scores[1] > scores[2] == 0.0


def test_numbers_match_with_or_without_thousands_separators() -> None:
    bm25 = BM25().fit(DOCS)
    assert int(np.argmax(bm25.scores("93,736"))) == 0
    assert int(np.argmax(bm25.scores("93736"))) == 0


def test_repeated_query_terms_count_once() -> None:
    bm25 = BM25().fit(DOCS)
    assert np.allclose(bm25.scores("weather weather weather"), bm25.scores("weather"))


def test_unfitted_index_raises() -> None:
    with pytest.raises(RuntimeError):
        BM25().scores("anything")
