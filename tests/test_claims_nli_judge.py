"""Claim extraction, the lexical and DeBERTa NLI wrappers, and the LLM judge."""

from __future__ import annotations

import json
from typing import ClassVar

import pytest

from finrag.generation import NO_ANSWER
from finrag.hallucination.claims import decompose, extract_claims, parse_json_object
from finrag.hallucination.judge import LLMJudge, quote_in_context
from finrag.hallucination.nli import DebertaNLI, LexicalNLI, best_scores
from finrag.llm.providers import LLMError
from finrag.schemas import Chunk, Claim, Verdict


class ScriptedLLM:
    name = "test:scripted"

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, system: str, prompt: str) -> str:
        self.prompts.append(prompt)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


# --- claims ----------------------------------------------------------------------------------


def test_claims_keep_citations_and_skip_non_factual_sentences() -> None:
    answer = (
        "Revenue rose 8.0% to $4.8 billion in fiscal 2024 [1][2]. "
        "The filings do not specify the CEO's salary. "
        f"{NO_ANSWER} Is that right? Fuel: 455 (2024); 512 (2023) [3]."
    )
    claims = extract_claims(answer)
    assert [(c.text, c.cited_sources) for c in claims] == [
        ("Revenue rose 8.0% to $4.8 billion in fiscal 2024.", [1, 2]),
        ("Fuel: 455 (2024); 512 (2023).", [3]),
    ]


def test_no_answer_has_no_claims() -> None:
    assert extract_claims(NO_ANSWER) == []


def test_decompose_splits_and_keeps_citations() -> None:
    claims = [Claim(text="Revenue rose 8% to $4.8B in fiscal 2024.", cited_sources=[1])]
    reply = json.dumps({"claims": [
        {"sentence": 1, "text": "Revenue rose 8% in fiscal 2024."},
        {"sentence": 1, "text": "Revenue was $4.8B in fiscal 2024."},
        {"sentence": 1, "text": "Revenue was $9.9B in fiscal 2024."},  # invented: dropped
    ]})  # fmt: skip
    out = decompose(claims, ScriptedLLM(f"Sure!\n```json\n{reply}\n```"))
    assert [c.text for c in out] == [
        "Revenue rose 8% in fiscal 2024.",
        "Revenue was $4.8B in fiscal 2024.",
    ]
    assert all(c.cited_sources == [1] for c in out)


@pytest.mark.parametrize("reply", ["not json at all", LLMError("down")])
def test_decompose_falls_back_to_the_sentences(reply: str | Exception) -> None:
    claims = [Claim(text="Revenue rose 8%.", cited_sources=[1])]
    assert decompose(claims, ScriptedLLM(reply)) == claims


def test_parse_json_object_handles_braces_in_strings() -> None:
    assert parse_json_object('x {"a": "}{", "b": {"c": 1}} y') == {"a": "}{", "b": {"c": 1}}
    with pytest.raises(ValueError):
        parse_json_object("[1, 2]")


# --- NLI -------------------------------------------------------------------------------------

PREMISE = "Fuel expense decreased to $455 million from $512 million as diesel prices eased."


def test_lexical_entails_a_paraphrase_with_synonyms() -> None:
    entail, contradict = LexicalNLI().score([(PREMISE, "Fuel expense fell in 2024.")])[0]
    assert entail >= 0.55 and contradict == 0.0


def test_lexical_contradicts_a_direction_flip_and_a_negation() -> None:
    nli = LexicalNLI()
    (_, flip), (_, neg) = nli.score([
        (PREMISE, "Fuel expense increased."),
        ("The company pays a quarterly dividend.", "The company does not pay a dividend."),
    ])  # fmt: skip
    assert flip >= 0.6 and neg >= 0.6


def test_lexical_penalises_a_missing_entity() -> None:
    premise = "Services revenue grew 13.4% to $1,707 million."
    right, swapped = LexicalNLI().score([(premise, "Services revenue grew."),
                                         (premise, "Wearables revenue grew.")])  # fmt: skip
    assert right[0] == 1.0
    assert swapped[0] < 0.55 and swapped[1] > 0


def test_lexical_expands_abbreviations() -> None:
    premise = "Diluted earnings per share: 3.44 (2024)"
    assert LexicalNLI().score([(premise, "Diluted EPS was $3.44 in fiscal 2024.")])[0][0] == 1.0


def test_best_scores_uses_the_top_two_joined() -> None:
    evidence = ["Revenue was $4.8 billion.", "Margin was 41.2%."]
    entail, _ = best_scores(
        LexicalNLI(), evidence, "Revenue was $4.8 billion and margin was 41.2%."
    )
    assert entail == 1.0
    assert best_scores(LexicalNLI(), [], "anything") == (0.0, 0.0)


class FakeCrossEncoder:
    class model:
        class config:
            id2label: ClassVar[dict[int, str]] = {0: "CONTRADICTION", 1: "ENTAILMENT", 2: "NEUTRAL"}

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> list[list[float]]:
        self.calls += 1
        return [[0.0, 5.0, 0.0] if "455" in h else [5.0, 0.0, 0.0] for _, h in pairs]


def test_deberta_softmax_label_order_and_cache() -> None:
    fake = FakeCrossEncoder()
    nli = DebertaNLI("fake", model=fake)
    pairs = [(PREMISE, "Fuel was $455 million."), (PREMISE, "Fuel was $9 million.")]
    (e1, c1), (e2, c2) = nli.score(pairs)
    assert e1 > 0.95 and c1 < 0.05 and c2 > 0.95 and e2 < 0.05
    nli.score(pairs)
    assert fake.calls == 1  # cached


# --- judge -----------------------------------------------------------------------------------

CHUNK = Chunk(
    id="BLFN_FY2024_10-K::item7::0001", doc_id="BLFN_FY2024_10-K", company="Bluefin Freight Corp.",
    ticker="BLFN", fiscal_year=2024, section="7", section_title="MD&A", text=PREMISE,
)  # fmt: skip


def _judge(verdict: str, quote: str) -> LLMJudge:
    reply = json.dumps({"verdict": verdict, "evidence_quote": quote, "reason": "because"})
    return LLMJudge(ScriptedLLM(reply))


def test_judge_with_a_verbatim_quote() -> None:
    judge = _judge("contradicted", "Fuel expense  decreased to $455 million")
    result = judge.judge("Fuel expense increased.", [CHUNK])
    assert result is not None
    assert result.verdict == Verdict.CONTRADICTED and result.quote_found
    prompt = judge.llm.prompts[0]  # type: ignore[attr-defined]
    assert "[1] BLFN | FY2024 | Item 7 MD&A" in prompt and prompt.endswith(
        "Claim: Fuel expense increased."
    )


def test_judge_with_an_invented_quote_is_not_trusted() -> None:
    result = _judge("supported", "Fuel expense rose to a record $900 million").judge("x", [CHUNK])
    assert result is not None
    assert result.verdict == Verdict.UNVERIFIABLE and not result.quote_found


def test_judge_failure_returns_none() -> None:
    assert LLMJudge(ScriptedLLM("no json")).judge("x", [CHUNK]) is None
    assert LLMJudge(ScriptedLLM('{"verdict": "maybe"}')).judge("x", [CHUNK]) is None


def test_quote_matching_ignores_case_spacing_and_pipes() -> None:
    table = CHUNK.model_copy(update={"text": "Fuel | 455 | 512", "is_table": True})
    assert quote_in_context("fuel 455 512", [table])
    assert not quote_in_context("Fuel", [table])  # too short to prove anything


def test_lexical_ignores_stop_words_that_stem_differently_and_scale_words() -> None:
    # "were" stems to "wer" and "million" is part of the number: neither is content.
    premise = "Apple Inc. (AAPL): Total net sales: 416,161 (2025); 391,035 (2024)"
    entail, contradict = LexicalNLI().score(
        [(premise, "AAPL's total net sales in FY2025 were $416,161 million.")]
    )[0]
    assert entail == 1.0 and contradict == 0.0


def test_lexical_finds_a_company_written_as_one_word() -> None:
    premise = "JPMORGAN CHASE & CO (JPM): Diluted earnings per share: 20.02 (2025)"
    entail, contradict = LexicalNLI().score(
        [(premise, "JPMorganChase's diluted earnings per share in 2025 were $20.02.")]
    )[0]
    assert entail == 1.0 and contradict == 0.0
