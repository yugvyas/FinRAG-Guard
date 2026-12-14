"""Signal D (optional): an LLM judge whose evidence quote must exist verbatim in the context."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from finrag.generation import source_header
from finrag.hallucination.claims import parse_json_object
from finrag.hallucination.evidence import ContextItem, as_chunks
from finrag.llm.providers import LLM, LLMError
from finrag.schemas import JudgeVerdict, RetrievedChunk, Verdict
from finrag.text import normalize_text

log = logging.getLogger(__name__)

JUDGE_SYSTEM = """\
You check one claim against numbered excerpts from SEC 10-K filings.
- "supported": the excerpts state the claim, with the same numbers, units and fiscal year.
- "contradicted": the excerpts state something incompatible (another number, year, direction or
  entity for the same fact).
- "unverifiable": the excerpts do not settle it either way.
Quote the single excerpt passage that decides it, copied character for character (at most 300
characters); use "" for unverifiable.
Reply with JSON only: {"verdict": "...", "evidence_quote": "...", "reason": "<one sentence>"}"""


def _squash(text: str) -> str:
    """Compare quotes ignoring case, whitespace, typographic quotes and table pipes."""
    text = normalize_text(text).lower().replace("|", " ")
    return re.sub(r"\s+", " ", text).strip(" .…\"'")


def quote_in_context(quote: str, context: Sequence[ContextItem]) -> bool:
    q = _squash(quote.replace("...", " ").replace("…", " "))
    if len(q) < 8:
        return False
    return any(q in _squash(c.text) for c in as_chunks(context))


class LLMJudge:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        self.name = f"judge:{llm.name}"

    def prompt(self, claim: str, context: Sequence[ContextItem]) -> str:
        blocks = []
        for n, chunk in enumerate(as_chunks(context), 1):
            header = source_header(n, RetrievedChunk(chunk=chunk, score=0.0))
            caption = f"\nCaption: {chunk.caption}" if chunk.caption else ""
            blocks.append(f"{header}{caption}\n{chunk.text}")
        return "Excerpts:\n\n" + "\n\n".join(blocks) + f"\n\nClaim: {claim}"

    def judge(self, claim: str, context: Sequence[ContextItem]) -> JudgeVerdict | None:
        """The judge's verdict, or None if the call or its JSON failed.

        A supported/contradicted verdict whose quote isn't in the context is downgraded to
        unverifiable: the judge can't hallucinate its evidence either.
        """
        try:
            data = parse_json_object(self.llm.complete(JUDGE_SYSTEM, self.prompt(claim, context)))
            verdict = Verdict(str(data.get("verdict", "")).strip().lower())
        except (LLMError, ValueError) as exc:
            log.warning("LLM judge failed: %s", exc)
            return None
        quote = str(data.get("evidence_quote") or "").strip() or None
        reason = str(data.get("reason") or "").strip()
        found = bool(quote) and quote_in_context(quote or "", context)
        if verdict != Verdict.UNVERIFIABLE and not found:
            reason = f"quote not found in the sources, so not trusted ({reason})".strip()
            verdict = Verdict.UNVERIFIABLE
        return JudgeVerdict(verdict=verdict, evidence_quote=quote, reason=reason, quote_found=found)
