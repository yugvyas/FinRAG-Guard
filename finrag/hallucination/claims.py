"""Claim extraction: an answer → atomic, checkable claims with the sources they cite."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence

from finrag.generation import NO_ANSWER
from finrag.llm.providers import LLM, LLMError
from finrag.schemas import Claim
from finrag.text import extract_citations, split_sentences

log = logging.getLogger(__name__)

# Sentences that state no fact about the filings: abstentions, hedges and meta-comments.
_NON_FACTUAL = re.compile(
    r"""(?ix)
    do(?:es)?\s+not\s+(?:contain|provide|mention|include|specify|disclose|say)
    | \bnot\s+(?:specified|stated|disclosed|available|provided|mentioned)\b
    | \b(?:cannot|can't|could\s+not|unable\s+to)\s+(?:be\s+)?
      (?:determine|determined|find|answer|verify|tell)
    | \b(?:it\s+is\s+)?unclear\b
    | \bnot\s+enough\s+information\b
    | ^(?:i\s|i'm\s|note\s+that\b|sources?:|answer:|please\b|let\s+me\b)
    """
)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def is_factual(sentence: str) -> bool:
    text = sentence.strip()
    words = len(re.findall(r"[A-Za-z]+", text))
    # Three words, or a label with a number: "Fuel: 455 (2024); 512 (2023)".
    if not text or text.endswith("?") or not (words >= 3 or (words and _NUMBER.search(text))):
        return False
    if text.rstrip(".") == NO_ANSWER.rstrip("."):
        return False
    return not _NON_FACTUAL.search(text)


def extract_claims(answer: str) -> list[Claim]:
    """One claim per factual sentence, its ``[n]`` markers moved into ``cited_sources``."""
    claims: list[Claim] = []
    for i, sentence in enumerate(split_sentences(answer)):
        text, cited = extract_citations(sentence)
        if is_factual(text):
            claims.append(Claim(text=text, cited_sources=cited, sentence=i))
    return claims


# --------------------------------------------------------------------------------------------
# Optional LLM decomposition
# --------------------------------------------------------------------------------------------

DECOMPOSE_SYSTEM = (
    "You split sentences from an answer about SEC filings into atomic factual claims. "
    "Each claim states exactly one fact and must be understandable on its own: repeat the "
    "subject, the company and the fiscal year when the sentence gives them. Copy every number, "
    "unit and year exactly as written. Do not add, infer or drop facts. "
    'Reply with JSON only: {"claims": [{"sentence": <number>, "text": "<claim>"}, ...]}'
)


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def decompose(claims: Sequence[Claim], llm: LLM) -> list[Claim]:
    """Ask the LLM to split compound sentences ("Revenue rose 8% to $4.8B" → 2 claims).

    Atomic claims keep their parent's citations. One that carries a number its parent doesn't
    is dropped (the decomposer may not invent facts either); a sentence left with nothing, or
    any failure to call or parse the LLM, keeps the original sentence.
    """
    if not claims:
        return []
    numbered = "\n".join(f"{i}. {c.text}" for i, c in enumerate(claims, 1))
    try:
        reply = llm.complete(DECOMPOSE_SYSTEM, f"Sentences:\n{numbered}")
        items = parse_json_object(reply).get("claims", [])
    except (LLMError, ValueError) as exc:
        log.warning("claim decomposition failed, using whole sentences: %s", exc)
        return list(claims)
    split: dict[int, list[str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("sentence", 0)) - 1
        except (TypeError, ValueError):
            continue
        text = str(item.get("text", "")).strip()
        if 0 <= idx < len(claims) and text and _numbers(text) <= _numbers(claims[idx].text):
            split.setdefault(idx, []).append(text)
    out: list[Claim] = []
    for i, claim in enumerate(claims):
        parts = split.get(i) or [claim.text]
        out.extend(claim.model_copy(update={"text": t}) for t in parts)
    return out


def parse_json_object(text: str) -> dict[str, object]:
    """The first JSON object in an LLM reply, tolerating code fences and chatter around it."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    depth, in_str, escape = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                value = json.loads(text[start : i + 1])
                if not isinstance(value, dict):
                    raise ValueError("the JSON is not an object")
                return value
    raise ValueError("unterminated JSON object in the reply")
