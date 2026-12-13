"""Hybrid retrieval: BM25 + dense vectors, fused with Reciprocal Rank Fusion.

Per query:

1. Route: tickers/company names → hard filter (falls back to the full corpus if nothing
   survives); fiscal years → soft boost.
2. BM25 and dense each return their top ``candidate_k`` (40) chunks.
3. RRF: ``score = Σ 1 / (rrf_k + rank)`` over the lists a chunk appears in (rrf_k = 60).
4. Year boost: x1.25 if the chunk is from a filing for that fiscal year, x1.1 if it mentions
   the year (a FY2024 10-K also reports FY2023 comparatives, so years never hard-filter).
5. Optional cross-encoder re-rank of the top ``rerank_candidates`` (18) → top ``top_k`` (6).

``mode="bm25"`` / ``"dense"`` run the same routing with a single list, for ablations.
"""

from __future__ import annotations

import json
import logging
import pickle
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from finrag.config import Settings, get_settings
from finrag.ingest.loader import read_chunks_jsonl, write_chunks_jsonl
from finrag.retrieval.bm25 import BM25
from finrag.retrieval.embeddings import Embedder, load_embedder, make_embedder
from finrag.retrieval.rerank import CrossEncoderReranker, Reranker
from finrag.retrieval.router import QueryIntent, QueryRouter
from finrag.schemas import Chunk, RetrievedChunk
from finrag.text import expand_abbreviations

logger = logging.getLogger(__name__)

Mode = Literal["hybrid", "bm25", "dense"]
INDEX_VERSION = 1
CHUNKS_FILE = "chunks.jsonl"
VECTORS_FILE = "vectors.npy"
BM25_FILE = "bm25.pkl"
META_FILE = "meta.json"


class HybridIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        bm25: BM25,
        embedder: Embedder,
        vectors: np.ndarray,
        settings: Settings | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        if len(chunks) != bm25.n_docs or len(chunks) != vectors.shape[0]:
            raise ValueError("chunks, BM25 rows and vectors are out of step")
        self.chunks = chunks
        self.bm25 = bm25
        self.embedder = embedder
        self.vectors = vectors
        self.settings = settings or get_settings()
        self.router = QueryRouter((c.ticker, c.company) for c in chunks)
        self._reranker = reranker
        self._tickers = np.array([c.ticker for c in chunks])
        self._years = np.array([c.fiscal_year for c in chunks])

    def __len__(self) -> int:
        return len(self.chunks)

    # ----------------------------------------------------------------------------------------
    # Build / persist
    # ----------------------------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        settings: Settings | None = None,
        embedder: Embedder | None = None,
    ) -> HybridIndex:
        if not chunks:
            raise ValueError("Cannot build an index from zero chunks")
        s = settings or get_settings()
        texts = [c.index_text() for c in chunks]
        bm25 = BM25(k1=s.bm25_k1, b=s.bm25_b).fit(texts)
        embedder = embedder or make_embedder(s)
        vectors = embedder.fit(texts)
        return cls(chunks, bm25, embedder, vectors, s)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        write_chunks_jsonl(self.chunks, directory / CHUNKS_FILE)
        np.save(directory / VECTORS_FILE, self.vectors)
        with (directory / BM25_FILE).open("wb") as f:
            pickle.dump(self.bm25, f, protocol=pickle.HIGHEST_PROTOCOL)
        self.embedder.save(directory)
        meta = {
            "version": INDEX_VERSION,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "n_chunks": len(self.chunks),
            "doc_ids": sorted({c.doc_id for c in self.chunks}),
            "embedder": self.embedder.name,
            "embed_model": getattr(self.embedder, "model_name", None),
            "dims": int(self.vectors.shape[1]),
            "bm25": {"k1": self.bm25.k1, "b": self.bm25.b},
        }
        (directory / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, settings: Settings | None = None) -> HybridIndex:
        """Load an index saved by :meth:`save`. Only load indexes you built: pickle runs code."""
        s = settings or get_settings()
        meta_path = directory / META_FILE
        if not meta_path.exists():
            raise FileNotFoundError(f"No index in {directory}; run `finrag index` first")
        meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("version") != INDEX_VERSION:
            raise ValueError(f"Index version {meta.get('version')} != {INDEX_VERSION}; rebuild it")
        if meta["embedder"] != s.embedder:
            logger.warning(
                "Index was built with embedder=%s; using it (FINRAG_EMBEDDER=%s is ignored)",
                meta["embedder"],
                s.embedder,
            )
        with (directory / BM25_FILE).open("rb") as f:
            bm25: BM25 = pickle.load(f)
        return cls(
            read_chunks_jsonl(directory / CHUNKS_FILE),
            bm25,
            load_embedder(directory, meta, s),
            np.load(directory / VECTORS_FILE),
            s,
        )

    # ----------------------------------------------------------------------------------------
    # Search
    # ----------------------------------------------------------------------------------------

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(self.settings.rerank_model)
        return self._reranker

    def route(self, query: str) -> QueryIntent:
        return self.router.parse(query)

    def _candidates(self, scores: np.ndarray, allowed: np.ndarray, *, positive: bool) -> list[int]:
        """Indices of the top ``candidate_k`` allowed chunks, best first."""
        keep = allowed & (scores > 0) if positive else allowed
        idx = np.flatnonzero(keep)
        if idx.size == 0:
            return []
        n = min(self.settings.candidate_k, idx.size)
        top = idx[np.argpartition(-scores[idx], n - 1)[:n]]
        return [int(i) for i in top[np.lexsort((top, -scores[top]))]]

    def search(
        self,
        query: str,
        k: int | None = None,
        *,
        mode: Mode = "hybrid",
        tickers: Sequence[str] | None = None,
        fiscal_years: Sequence[int] | None = None,
        rerank: bool | None = None,
    ) -> list[RetrievedChunk]:
        """Top ``k`` chunks for ``query``. ``tickers`` / ``fiscal_years`` override routing."""
        s = self.settings
        k = k or s.top_k
        intent = self.route(query)
        query = expand_abbreviations(query)  # "EPS" also searches "earnings per share"
        tickers = list(intent.tickers if tickers is None else tickers)
        years = list(intent.fiscal_years if fiscal_years is None else fiscal_years)

        allowed = np.isin(self._tickers, tickers) if tickers else np.ones(len(self), bool)
        if not allowed.any():
            allowed = np.ones(len(self), bool)  # unknown ticker: search everything

        fused: dict[int, float] = {}
        bm25_rank: dict[int, int] = {}
        dense_rank: dict[int, int] = {}
        if mode in ("hybrid", "bm25"):
            ranked = self._candidates(self.bm25.scores(query), allowed, positive=True)
            for rank, i in enumerate(ranked, 1):
                bm25_rank[i] = rank
                fused[i] = fused.get(i, 0.0) + 1.0 / (s.rrf_k + rank)
        if mode in ("hybrid", "dense"):
            sims = self.vectors @ self.embedder.embed_query(query)
            ranked = self._candidates(sims, allowed, positive=False)
            for rank, i in enumerate(ranked, 1):
                dense_rank[i] = rank
                fused[i] = fused.get(i, 0.0) + 1.0 / (s.rrf_k + rank)

        if years:
            mention = re.compile(r"(?<!\d)(?:" + "|".join(map(str, years)) + r")(?!\d)")
            for i in fused:
                if self._years[i] in years:
                    fused[i] *= s.year_boost_filing
                if mention.search(self.chunks[i].text):
                    fused[i] *= s.year_boost_mention

        do_rerank = s.rerank if rerank is None else rerank
        n = max(k, s.rerank_candidates) if do_rerank else k
        order = sorted(fused, key=lambda i: (-fused[i], i))[:n]
        results = [
            RetrievedChunk(
                chunk=self.chunks[i],
                score=fused[i],
                bm25_rank=bm25_rank.get(i),
                dense_rank=dense_rank.get(i),
            )
            for i in order
        ]
        if do_rerank and results:
            scores = self.reranker.score(query, [r.chunk.index_text() for r in results])
            for r, score in zip(results, scores, strict=True):
                r.rerank_score = score
            results.sort(key=lambda r: -(r.rerank_score or 0.0))
        return results[:k]
