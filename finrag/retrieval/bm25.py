"""Okapi BM25 over unigrams and bigrams, on a scikit-learn sparse matrix.

Terms are hashed (``HashingVectorizer``) rather than kept in a vocabulary, so the index has no
multi-megabyte term dictionary to pickle even though it keeps every bigram and every unique
number ("391035"). With 2**22 buckets, collisions are negligible at this corpus size.

At fit time each document row stores its per-term BM25 weight::

    w(t, d) = idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))
    idf(t)  = ln(1 + (N - df + 0.5) / (df + 0.5))

so scoring a query is one sparse matrix-vector product over the query's distinct terms.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer

from finrag.text import tokenize

N_FEATURES = 2**22


def analyze(text: str) -> list[str]:
    """Tokens used for BM25: lower-cased words and numbers, stopwords removed."""
    return tokenize(text, drop_stopwords=True, stem_words=True)


def _vectorizer() -> HashingVectorizer:
    return HashingVectorizer(
        tokenizer=analyze,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        n_features=N_FEATURES,
        alternate_sign=False,
        norm=None,
    )


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.weights: sparse.csr_matrix | None = None  # (n_docs, N_FEATURES)

    @property
    def n_docs(self) -> int:
        return 0 if self.weights is None else self.weights.shape[0]

    def fit(self, texts: list[str]) -> BM25:
        tf = _vectorizer().transform(texts).tocsr().astype(np.float32)
        n_docs = tf.shape[0]
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = float(doc_len.mean()) if n_docs else 0.0
        df = np.bincount(tf.indices, minlength=N_FEATURES)
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        # Rewrite each stored tf in place as its BM25 weight.
        norm = self.k1 * (1 - self.b + self.b * doc_len / avgdl) if avgdl else np.zeros(n_docs)
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        tfv = tf.data
        tf.data = idf[tf.indices] * tfv * (self.k1 + 1) / (tfv + norm[rows])
        self.weights = tf
        return self

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document for ``query`` (0 for documents sharing no term)."""
        if self.weights is None:
            raise RuntimeError("BM25 index is not fitted")
        q = _vectorizer().transform([query])
        q.data[:] = 1.0  # each distinct query term counts once
        return np.asarray((self.weights @ q.T).toarray()).ravel()
