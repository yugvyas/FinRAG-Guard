"""Question → retrieve → generate (→ check, from Phase 4)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

from finrag.config import Settings, get_settings
from finrag.generation import generate
from finrag.llm.providers import LLM, make_llm
from finrag.retrieval.index import HybridIndex
from finrag.schemas import RAGAnswer


class Pipeline:
    def __init__(self, index: HybridIndex, llm: LLM, settings: Settings | None = None) -> None:
        self.index = index
        self.llm = llm
        self.settings = settings or get_settings()

    @classmethod
    def from_settings(
        cls, settings: Settings | None = None, index_dir: Path | None = None
    ) -> Pipeline:
        s = settings or get_settings()
        return cls(HybridIndex.load(index_dir or s.index_dir, s), make_llm(s), s)

    def ask(
        self,
        question: str,
        k: int | None = None,
        *,
        tickers: Sequence[str] | None = None,
        fiscal_years: Sequence[int] | None = None,
    ) -> RAGAnswer:
        start = time.perf_counter()
        sources = self.index.search(question, k, tickers=tickers, fiscal_years=fiscal_years)
        retrieved = time.perf_counter()
        answer = generate(question, sources, self.llm)
        done = time.perf_counter()
        return RAGAnswer(
            question=question,
            answer=answer,
            sources=sources,
            llm=self.llm.name,
            timings_ms={
                "retrieve": round(1000 * (retrieved - start), 1),
                "generate": round(1000 * (done - retrieved), 1),
            },
        )
