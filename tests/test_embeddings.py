from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from finrag.config import Settings
from finrag.retrieval.embeddings import (
    BGE_QUERY_PREFIX,
    LSAEmbedder,
    SentenceTransformerEmbedder,
    load_embedder,
    make_embedder,
)

DOCS = [
    "Services revenue grew on higher subscription and cloud revenue.",
    "Cloud services revenue rose as subscriptions increased.",
    "Crude oil production fell because of lower drilling activity.",
    "Oil and gas production declined at the upstream fields.",
    "The board declared a quarterly dividend for shareholders.",
    "Shareholders received a higher quarterly dividend from the board.",
]


def test_lsa_vectors_are_normalised_and_deterministic() -> None:
    a = LSAEmbedder(dims=4).fit(DOCS)
    b = LSAEmbedder(dims=4).fit(DOCS)
    assert a.shape[0] == len(DOCS)
    assert a.dtype == np.float32
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert np.allclose(a, b)


def test_lsa_query_lands_near_its_topic() -> None:
    embedder = LSAEmbedder(dims=4)
    vectors = embedder.fit(DOCS)
    best = int(np.argmax(vectors @ embedder.embed_query("oil production")))
    assert best in (2, 3)


def test_lsa_save_and_load(tmp_path: Path) -> None:
    embedder = LSAEmbedder(dims=4)
    embedder.fit(DOCS)
    embedder.save(tmp_path)
    loaded = load_embedder(tmp_path, {"embedder": "lsa"})
    assert np.allclose(loaded.embed_query("dividend"), embedder.embed_query("dividend"))


def test_unfitted_lsa_raises() -> None:
    with pytest.raises(RuntimeError):
        LSAEmbedder().embed_query("x")


def test_make_embedder_follows_settings() -> None:
    assert isinstance(make_embedder(Settings(embedder="lsa")), LSAEmbedder)
    bge = make_embedder(Settings(embedder="bge", embed_model="BAAI/bge-small-en-v1.5"))
    assert isinstance(bge, SentenceTransformerEmbedder)
    assert bge.query_prefix == BGE_QUERY_PREFIX
    assert SentenceTransformerEmbedder("some/other-model").query_prefix == ""


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], **kwargs: Any) -> np.ndarray:
        self.calls.append(texts)
        assert kwargs["normalize_embeddings"] is True
        return np.ones((len(texts), 3)) / np.sqrt(3)


def test_bge_prefixes_queries_but_not_passages() -> None:
    embedder = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
    embedder._model = FakeModel()
    vectors = embedder.fit(["passage one", "passage two"])
    query = embedder.embed_query("what is revenue?")
    assert vectors.shape == (2, 3) and vectors.dtype == np.float32
    assert query.shape == (3,)
    assert embedder._model.calls == [
        ["passage one", "passage two"],
        [BGE_QUERY_PREFIX + "what is revenue?"],
    ]
