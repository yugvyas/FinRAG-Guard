"""Dense embedders. LSA is the offline default; sentence-transformers (BGE) needs the [ml] extra.

Every embedder returns L2-normalised float32 vectors, so cosine similarity is a dot product.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from finrag.config import Settings, get_settings
from finrag.text import tokenize

# BGE v1.5 retrieval models expect this prefix on queries (not on passages).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_SMALL_CORPUS = 50


def _analyze(text: str) -> list[str]:
    return tokenize(text, drop_stopwords=True, stem_words=True)


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> np.ndarray:
        """Fit (if the embedder learns from the corpus) and embed the documents."""
        ...

    def embed_query(self, text: str) -> np.ndarray: ...

    def save(self, directory: Path) -> None: ...


class LSAEmbedder:
    """TF-IDF (unigrams + bigrams) → truncated SVD → L2 normalise. Deterministic, CPU-only."""

    name = "lsa"
    _FILE = "lsa.pkl"

    def __init__(self, dims: int = 256, max_features: int = 40_000) -> None:
        self.dims = dims
        self.max_features = max_features
        self._tfidf: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None

    def fit(self, texts: list[str]) -> np.ndarray:
        # Drop hapaxes and near-universal terms, except in tiny corpora (tests, a single filing
        # section) where those cut-offs would leave no vocabulary at all.
        small = len(texts) < _SMALL_CORPUS
        self._tfidf = TfidfVectorizer(
            tokenizer=_analyze,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=1 if small else 2,
            max_df=1.0 if small else 0.5,
            max_features=self.max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        x = self._tfidf.fit_transform(texts)
        dims = max(1, min(self.dims, x.shape[1] - 1, x.shape[0] - 1))
        self._svd = TruncatedSVD(n_components=dims, random_state=0)
        vectors = self._svd.fit_transform(x)
        # float32 halves the saved components (dims x max_features) with no effect on ranking.
        self._svd.components_ = self._svd.components_.astype(np.float32)
        return normalize(vectors).astype(np.float32)

    def _transform(self, texts: list[str]) -> np.ndarray:
        if self._tfidf is None or self._svd is None:
            raise RuntimeError("LSA embedder is not fitted")
        return normalize(self._svd.transform(self._tfidf.transform(texts))).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._transform([text])[0]

    def save(self, directory: Path) -> None:
        with (directory / self._FILE).open("wb") as f:
            pickle.dump({"dims": self.dims, "tfidf": self._tfidf, "svd": self._svd}, f)

    @classmethod
    def load(cls, directory: Path) -> LSAEmbedder:
        # Only load index files you built yourself: pickle can run code.
        with (directory / cls._FILE).open("rb") as f:
            state: dict[str, Any] = pickle.load(f)
        embedder = cls(dims=state["dims"])
        embedder._tfidf, embedder._svd = state["tfidf"], state["svd"]
        return embedder


class SentenceTransformerEmbedder:
    """Any sentence-transformers model; BGE models get their query instruction prefix."""

    name = "bge"

    def __init__(self, model_name: str, batch_size: int = 64) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: Any = None

    @property
    def query_prefix(self) -> str:
        return BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - depends on the [ml] extra
                raise RuntimeError(
                    "FINRAG_EMBEDDER=bge needs the ml extra: pip install -e '.[ml]'"
                ) from exc
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._load_model().encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 1000,
        )
        return np.asarray(vectors, dtype=np.float32)

    def fit(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.query_prefix + text])[0]

    def save(self, directory: Path) -> None:
        pass  # nothing to save beyond the model name, which goes in meta.json


def make_embedder(settings: Settings | None = None) -> Embedder:
    s = settings or get_settings()
    if s.embedder == "bge":
        return SentenceTransformerEmbedder(s.embed_model, batch_size=s.embed_batch_size)
    return LSAEmbedder(dims=s.lsa_dims, max_features=s.lsa_max_features)


def load_embedder(
    directory: Path, meta: dict[str, Any], settings: Settings | None = None
) -> Embedder:
    """Recreate the embedder an index was built with (from its meta.json)."""
    s = settings or get_settings()
    if meta["embedder"] == "lsa":
        return LSAEmbedder.load(directory)
    return SentenceTransformerEmbedder(meta["embed_model"], batch_size=s.embed_batch_size)
