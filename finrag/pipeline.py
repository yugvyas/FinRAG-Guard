"""Question → retrieve → generate → check."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

from finrag.config import Settings, get_settings
from finrag.generation import NO_ANSWER, generate
from finrag.hallucination.checker import Checker
from finrag.llm.providers import LLM, make_llm
from finrag.retrieval.index import HybridIndex
from finrag.schemas import CheckReport, RAGAnswer


class Pipeline:
    def __init__(
        self,
        index: HybridIndex,
        llm: LLM,
        settings: Settings | None = None,
        checker: Checker | None = None,
    ) -> None:
        self.index = index
        self.llm = llm
        self.settings = settings or get_settings()
        self.checker = checker or Checker(self.settings)

    @classmethod
    def from_settings(
        cls, settings: Settings | None = None, index_dir: Path | None = None
    ) -> Pipeline:
        s = settings or get_settings()
        llm = make_llm(s)
        return cls(
            HybridIndex.load(index_dir or s.index_dir, s), llm, s, Checker.from_settings(s, llm)
        )

    def ask(
        self,
        question: str,
        k: int | None = None,
        *,
        tickers: Sequence[str] | None = None,
        fiscal_years: Sequence[int] | None = None,
        check: bool = True,
    ) -> RAGAnswer:
        start = time.perf_counter()
        sources = self.index.search(question, k, tickers=tickers, fiscal_years=fiscal_years)
        retrieved = time.perf_counter()
        answer = generate(question, sources, self.llm)
        generated = time.perf_counter()
        timings = {
            "retrieve": round(1000 * (retrieved - start), 1),
            "generate": round(1000 * (generated - retrieved), 1),
        }
        report = None
        if check:
            if answer == NO_ANSWER:
                report = CheckReport(risk_threshold=self.settings.risk_threshold)
            else:
                report = self.checker.check(answer, sources)
            timings["check"] = round(1000 * (time.perf_counter() - generated), 1)
        return RAGAnswer(
            question=question,
            answer=answer,
            sources=sources,
            report=report,
            llm=self.llm.name,
            timings_ms=timings,
        )
