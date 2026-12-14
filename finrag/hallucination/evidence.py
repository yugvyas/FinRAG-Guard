"""Evidence alignment: split the context into sentences and find the best ones for a claim."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from finrag.hallucination.numeric import parse_caption_scale
from finrag.ingest.chunker import table_sentences
from finrag.schemas import Chunk, ContextSentence, RetrievedChunk
from finrag.text import split_sentences, tokenize

ContextItem = Chunk | RetrievedChunk


def as_chunks(context: Sequence[ContextItem]) -> list[Chunk]:
    return [c.chunk if isinstance(c, RetrievedChunk) else c for c in context]


def context_sentences(context: Sequence[ContextItem]) -> list[ContextSentence]:
    """Every sentence of every chunk, numbered by its chunk's ``[n]`` (1-based).

    Table rows are rendered with their column labels ("Fuel: 455 (2024); 512 (2023)") and carry
    the caption's scale, so the numeric verifier knows 455 means $455 million.
    """
    out: list[ContextSentence] = []
    for n, chunk in enumerate(as_chunks(context), 1):
        year = chunk.fiscal_year or None
        if chunk.is_table:
            scale = parse_caption_scale(chunk.caption) or parse_caption_scale(
                chunk.text.split("\n", 1)[0]
            )
            texts = table_sentences(chunk.text)
        else:
            scale = None
            texts = [s for s in split_sentences(chunk.text) if len(s.strip()) > 3]
        out.extend(
            ContextSentence(
                text=t,
                chunk_id=chunk.id,
                source_index=n,
                fiscal_year=year,
                scale=scale,
                is_table=chunk.is_table,
                company=chunk.company,
                ticker=chunk.ticker,
                caption=chunk.caption if chunk.is_table else None,
            )
            for t in texts
        )
    return out


def _terms(text: str) -> list[str]:
    return tokenize(text, drop_stopwords=True, stem_words=True)


class SentenceBM25:
    """Okapi BM25 over the context sentences of one answer: small, so plain Python."""

    def __init__(self, sentences: Sequence[ContextSentence], k1: float = 1.2, b: float = 0.75):
        self.sentences = list(sentences)
        self.docs = [Counter(_terms(s.premise)) for s in self.sentences]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, text: str) -> list[float]:
        query = set(_terms(text))
        out = []
        for d, length in zip(self.docs, self.lengths, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / max(self.avg, 1e-9))
            out.append(
                sum(self.idf[t] * d[t] * (self.k1 + 1) / (d[t] + norm) for t in query if t in d)
            )
        return out


def align(
    claim: str,
    bm25: SentenceBM25,
    cited: Sequence[int] = (),
    top_k: int = 3,
) -> list[tuple[int, float]]:
    """(sentence index, score) of the top-k sentences for the claim, plus the best sentence of
    each cited chunk when it isn't already among them. Highest score first."""
    scores = bm25.scores(claim)
    ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    picked = [i for i in ranked[:top_k] if scores[i] > 0]
    for n in cited:
        own = [i for i in ranked if bm25.sentences[i].source_index == n and scores[i] > 0]
        if own and own[0] not in picked:
            picked.append(own[0])
    return sorted(((i, scores[i]) for i in picked), key=lambda x: (-x[1], x[0]))


def chunks_from_json(data: object) -> list[Chunk]:
    """Context chunks from parsed JSON: a ``RAGAnswer`` (its sources), or a list of ``Chunk`` /
    ``RetrievedChunk`` objects or plain strings (for auditing another system's context)."""
    if isinstance(data, dict) and "sources" in data:
        data = data["sources"]
    if not isinstance(data, list):
        raise ValueError("context must be a RAGAnswer or a list of chunks or strings")
    out: list[Chunk] = []
    for i, item in enumerate(data, 1):
        if isinstance(item, str):
            out.append(
                Chunk(
                    id=f"context::{i:04d}",
                    doc_id="context",
                    company="",
                    ticker="",
                    fiscal_year=0,
                    section="full",
                    text=item,
                )
            )
        elif isinstance(item, dict) and "chunk" in item:
            out.append(RetrievedChunk.model_validate(item).chunk)
        else:
            out.append(Chunk.model_validate(item))
    return out
