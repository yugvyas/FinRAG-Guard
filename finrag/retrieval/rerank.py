"""Optional cross-encoder re-ranking (needs the [ml] extra). Offline, re-ranking is skipped."""

from __future__ import annotations

from typing import Any, Protocol


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]:
        """Relevance of each passage to the query; higher is better."""
        ...


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any = None

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:  # pragma: no cover - depends on the [ml] extra
                raise RuntimeError(
                    "FINRAG_RERANK=true needs the ml extra: pip install -e '.[ml]'"
                ) from exc
            self._model = CrossEncoder(self.model_name, device="cpu")
        scores = self._model.predict([(query, p) for p in passages], show_progress_bar=False)
        return [float(s) for s in scores]
