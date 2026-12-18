"""Signal A: number extraction formats, normalisation, tolerance, direction and period checks."""

from __future__ import annotations

import pytest

from finrag.hallucination.numeric import (
    close,
    extract_quantities,
    parse_caption_scale,
    significant_digits,
    verify,
)
from finrag.schemas import ContextSentence, NumericStatus


def one(text: str, **kw: object):  # type: ignore[no-untyped-def]
    qs = extract_quantities(text, **kw)  # type: ignore[arg-type]
    assert len(qs) == 1, [q.text for q in qs]
    return qs[0]


def ctx(*texts: str, year: int | None = 2024, scale: float | None = None) -> list[ContextSentence]:
    return [
        ContextSentence(text=t, chunk_id=f"c{i}", source_index=i, fiscal_year=year, scale=scale)
        for i, t in enumerate(texts, 1)
    ]


# --- formats ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        ("Revenue was $1.2 billion.", "currency", 1.2e9),
        ("Revenue was $4,812 million.", "currency", 4.812e9),
        ("Revenue was $4.8B.", "currency", 4.8e9),
        ("Cash of $350 thousand.", "currency", 3.5e5),
        ("A loss of $(3.2) million.", "currency", -3.2e6),
        ("Net loss of (1,234).", "count", -1234.0),
        ("Margin was 12.3 percent.", "percent", 12.3),
        ("Margin was 41.2%.", "percent", 41.2),
        ("Change of (5.2)% this year.", "percent", -5.2),
        ("Margin fell 2.1 percentage points.", "percent", 2.1),
        ("Margin rose 150 basis points.", "bps", 150.0),
        ("Margin fell 210 bps.", "bps", 210.0),
        ("Net income was $0.92 per diluted share.", "per_share", 0.92),
        ("Diluted earnings per share: 3.44 (2024)", "per_share", 3.44),
        ("We had approximately 36,000 employees.", "count", 36000.0),
    ],
)
def test_formats(text: str, kind: str, value: float) -> None:
    q = one(text)
    assert q.kind == kind
    assert q.value == pytest.approx(value)


def test_minus_sign_is_negative_but_a_range_dash_is_not() -> None:
    assert one("Operating cash flow was -$3 million.").value == pytest.approx(-3e6)
    values = [q.value for q in extract_quantities("Growth of 5%\u20137% is expected.")]
    assert values == [5.0, 7.0]


@pytest.mark.parametrize(
    "text",
    [
        "See Item 7 and Note 3 of the Form 10-K.",
        "Results since COVID-19 improved.",
        "As of September 30, 2024 we reported.",
        "Under Rule 10b5-1 plans and Tier 1 capital.",
        "Programs (1) were announced.",
        "In fiscal 2024 and FY23 the company grew.",
    ],
)
def test_years_dates_and_identifiers_are_not_values(text: str) -> None:
    assert extract_quantities(text) == ()


def test_a_parenthesised_digit_in_a_table_cell_is_a_value() -> None:
    assert one("Other: (5) (2024)").value == -5.0


def test_scale_words_normalise_to_the_same_value() -> None:
    a, b = one("$1.2 billion"), one("$1,200 million")
    assert a.value == pytest.approx(b.value) == pytest.approx(1.2e9)


def test_scale_word_beats_nearby_per_share() -> None:
    qs = extract_quantities("Diluted earnings per share was $3.44 and net income was $688 million")
    assert [(q.kind, q.value) for q in qs] == [("per_share", 3.44), ("currency", 6.88e8)]


@pytest.mark.parametrize(
    ("caption", "scale"),
    [
        ("(In millions, except per-share amounts)", 1e6),
        ("($ in thousands)", 1e3),
        ("Amounts in billions", 1e9),
        ("Revenue by segment", None),
        (None, None),
    ],
)
def test_caption_scale(caption: str | None, scale: float | None) -> None:
    assert parse_caption_scale(caption) == scale


def test_caption_scales_amounts_but_not_per_share_or_percent() -> None:
    assert one("Fuel: 455 (2024)", caption_scale=1e6).value == pytest.approx(4.55e8)
    assert one("Diluted earnings per share: 3.44 (2024)", caption_scale=1e6).value == 3.44
    assert one("Gross margin: 41.2% (2024)", caption_scale=1e6).value == 41.2


# --- years and context -----------------------------------------------------------------------


def test_years_attach_to_their_quantities() -> None:
    qs = extract_quantities(
        "Gross margin was 41.2% in fiscal 2024, up 140 basis points from 39.8% in fiscal 2023"
    )
    assert [(q.text, q.year) for q in qs] == [
        ("41.2%", 2024),
        ("140 basis points", None),
        ("39.8%", 2023),
    ]


def test_table_columns_give_years() -> None:
    qs = extract_quantities("Services: 1,707 (2024); 1,505 (2023); 13.4% (Change)")
    assert [q.year for q in qs] == [2024, 2023, None]
    assert all(q.context == frozenset({"servic"}) for q in qs)


def test_a_unit_word_may_sit_between_value_and_column() -> None:
    qs = extract_quantities(
        "Lease term: 11.9 years (December 31, 2024); 10.2 years (December 31, 2023)"
    )
    assert [(q.raw, q.year) for q in qs] == [(11.9, 2024), (10.2, 2023)]


def test_a_single_free_year_dates_the_sentence() -> None:
    assert one("During 2024, revenue was $4.8 billion.").year == 2024


def test_value_after_from_is_the_prior_year() -> None:
    qs = extract_quantities(
        "Fuel expense decreased to $455 million from $512 million", default_year=2024
    )
    assert [q.year for q in qs] == [2024, 2023]


def test_direction_words() -> None:
    qs = extract_quantities("Operating margin was 6.1%, down 210 bps from 8.2% in 2023")
    assert [q.direction for q in qs] == [-1, -1, -1]
    assert one("Services revenue grew 13.4%").direction == 1
    assert one("Change: (5.2)% (2024)").direction == -1


# --- tolerance -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("evidence", "matches"),
    [
        ("$1.15 billion", True),  # the low end of what "$1.2 billion" rounds from
        ("$1.25 billion", True),
        ("$1,180 million", True),
        ("$1.27 billion", False),
        ("$1.2 million", False),  # a scale swap
    ],
)
def test_rounding_precision(evidence: str, matches: bool) -> None:
    assert close(one("$1.2 billion"), one(evidence), rel_tol=0.0) is matches


def test_relative_tolerance() -> None:
    claim, evidence = one("$4.81 billion"), one("$4,900 million")
    assert close(claim, evidence, rel_tol=0.02)
    assert not close(claim, evidence, rel_tol=0.01)


TESLA_TABLE = ctx("Total revenues: 97,690 (2024); 96,773 (2023); 81,462 (2022)", scale=1e6)


def test_an_exact_figure_gets_no_relative_tolerance() -> None:
    # 97,690 is printed to the unit, so it means 97,689.5-97,690.5: it is not 2023's 96,773,
    # even though the two are only 0.95% apart. It is the 2024 figure: a period swap.
    report = verify("Total revenues were $97,690 million in 2023.", TESLA_TABLE)
    assert report.checks[0].status == NumericStatus.MISMATCH
    assert report.period_mismatch
    assert not close(one("$97,690 million"), one("$96,773 million"), rel_tol=0.02)


def test_a_rounded_figure_keeps_the_relative_tolerance() -> None:
    # Three significant digits read as rounded: 2% still applies.
    assert close(one("$4.81 billion"), one("$4,900 million"), rel_tol=0.02)
    assert close(one("about 166,000 employees"), one("164,500 employees"), rel_tol=0.02)
    report = verify("Total revenues were $96.8 billion in 2023.", TESLA_TABLE)
    assert report.checks[0].status == NumericStatus.MATCH


def test_unknown_scale_tries_common_scales() -> None:
    # A bare "58,471" with no caption can still match "$58.5 billion"...
    assert close(one("$58.5 billion"), one("Net income: 58,471 (2024)"), rel_tol=0.02)
    # ...and two bare numbers are compared as printed.
    assert close(one("Net income: 58,471"), one("Net income: 58,471"), rel_tol=0.0)


# --- verify ----------------------------------------------------------------------------------

FUEL = ctx(
    "Fuel expense decreased to $455 million from $512 million as diesel prices eased.",
)
FUEL_TABLE = ctx("Fuel: 455 (2024); 512 (2023)", scale=1e6)


def test_match() -> None:
    report = verify("Fuel expense was $455 million in 2024.", FUEL)
    assert [c.status for c in report.checks] == [NumericStatus.MATCH]
    assert report.all_match and not report.has_mismatch


def test_match_against_a_scaled_table_row() -> None:
    report = verify("Fuel expense was $0.455 billion in 2024.", FUEL_TABLE)
    assert report.checks[0].status == NumericStatus.MATCH
    assert report.checks[0].evidence_value == pytest.approx(4.55e8)


def test_wrong_number_is_a_mismatch() -> None:
    report = verify("Fuel expense was $482 million in 2024.", FUEL)
    assert report.checks[0].status == NumericStatus.MISMATCH
    assert "482" in report.reasons[0]


def test_scale_swap_is_a_mismatch() -> None:
    report = verify("Fuel expense was $455 billion in 2024.", FUEL_TABLE)
    assert report.checks[0].status == NumericStatus.MISMATCH


def test_period_swap() -> None:
    report = verify("Fuel expense was $512 million in 2024.", FUEL_TABLE)
    assert report.period_mismatch
    assert report.checks[0].status == NumericStatus.MISMATCH


REVENUE_TABLE = ctx("Total revenues: 95,341 (2024); 94,133 (2023); 78,453 (2022)", scale=1e6)


def test_near_another_years_figure_is_a_number_mismatch_not_a_period_swap() -> None:
    # 95,231 is within the 2% tolerance of 2024's 95,341 but is not that figure as printed;
    # 2022 has its own figure, so the reason is the number, not the period.
    report = verify("Total revenues: 95,231 (2022).", REVENUE_TABLE)
    assert report.checks[0].status == NumericStatus.MISMATCH
    assert not report.period_mismatch
    assert report.reasons[0].startswith("number: the claim says 95,231, the evidence 78,453")


def test_near_another_years_figure_with_no_own_figure_says_close() -> None:
    # 2025 has no figure in the table, so for a rounded claim the nearest explanation is the
    # period. An exact figure ("95,231") is not close to 95,341 at all, so it is absent.
    report = verify("Total revenues were $95.2 billion in 2025.", REVENUE_TABLE)
    assert report.period_mismatch
    assert "is close to the 2024 figure (95,341), not 2025's" in report.reasons[0]
    exact = verify("Total revenues: 95,231 (2025).", REVENUE_TABLE)
    assert exact.checks[0].status == NumericStatus.ABSENT and not exact.period_mismatch


def test_period_swap_in_a_table_copies_the_other_years_figure() -> None:
    report = verify("Total revenues: 95,341 (2022).", REVENUE_TABLE)
    assert report.period_mismatch
    assert report.reasons[0].startswith("period: 95,341 is the 2024 figure, not 2022")


def test_direction_flip() -> None:
    report = verify("Fuel expense increased to $455 million from $512 million.", FUEL)
    assert report.direction_mismatch


def test_number_about_something_else_is_absent_not_a_mismatch() -> None:
    report = verify("The company has 3,100 trucks.", FUEL)
    assert report.checks[0].status == NumericStatus.ABSENT
    assert report.absent_share == 1.0


def test_company_names_are_ignored_in_context() -> None:
    claim = "Bluefin's fuel expense was $455 million in 2024."
    assert verify(claim, FUEL_TABLE, ignore=frozenset({"bluefin"})).all_match
    assert "bluefin" in extract_quantities(claim)[0].context  # without ignore it dilutes it


def test_claim_without_numbers_has_no_checks() -> None:
    report = verify("Fuel expense decreased as diesel prices eased.", FUEL)
    assert report.checks == [] and report.all_match and report.absent_share == 0.0


# --- real LLM answers (eval/real_world.jsonl, the development half) ---------------------------

BUYBACK = ctx(
    "During 2026, the Company repurchased 297 million shares of its common stock for "
    "$85.8 billion.",
    year=2026,
)


def test_exact_distinctive_figure_matches_despite_different_wording() -> None:
    # "buybacks" vs "repurchased ... common stock": one shared word, below the usual overlap,
    # but $85.8 billion and 297 million are copied exactly and nothing contradicts them.
    claim = "Apple spent $85.8 billion on share buybacks in fiscal 2026, and it repurchased 297 million shares during the same period."  # noqa: E501
    report = verify(claim, BUYBACK, ignore=frozenset({"appl"}))
    assert [c.status for c in report.checks] == [NumericStatus.MATCH, NumericStatus.MATCH]


def test_exact_figure_with_no_shared_word_stays_absent() -> None:
    # An entity swap keeps the number and changes what it measures: still not a match.
    assert verify("Salaries were $455 million in 2024.", FUEL_TABLE).checks[0].status == (
        NumericStatus.ABSENT
    )


def test_short_exact_figure_needs_the_usual_overlap() -> None:
    # Two significant digits coincide too easily ("23%" is everywhere).
    report = verify(
        "Capital spending on new stores rose 23% in 2024.",
        ctx("Advertising costs on digital platforms increased 23% in 2024."),
    )
    assert report.checks[0].status == NumericStatus.ABSENT


def test_year_after_compared_to_does_not_date_the_other_figures() -> None:
    q = extract_quantities(
        "Greater China sales decreased by 4% in fiscal 2025 compared to fiscal 2024, "
        "reaching $64,377 million."
    )
    assert q[0].year == 2025 and q[1].year != 2024
    table = ctx("Greater China: 64,377 (2025); (4)% (Change); 66,952 (2024)", year=2025, scale=1e6)
    claim = (
        "Apple's Greater China sales decreased by 4% in fiscal 2025 compared to fiscal 2024, "
        "reaching $64,377 million."
    )
    report = verify(claim, table, ignore=frozenset({"appl"}))
    assert not report.period_mismatch and report.all_match


@pytest.mark.parametrize(
    ("text", "digits"),
    [("$85.8 billion", 3), ("297 million", 3), ("24,875", 5), ("$20.02", 4), ("0.455", 3),
     ("1,000", 1), ("23%", 2), ("(5,349)", 4), ("$1.20", 3)],
)  # fmt: skip
def test_significant_digits(text: str, digits: int) -> None:
    assert significant_digits(extract_quantities(text)[0]) == digits


@pytest.mark.parametrize(
    "tail", ["compared to fiscal 2024", "compared with 2024", "from the fiscal year 2024",
             "versus 2024", "vs. FY2024"],
)  # fmt: skip
def test_prior_year_forms_do_not_date_other_figures(tail: str) -> None:
    q = extract_quantities(f"Sales were $64,377 million, {tail}.", default_year=2025)
    assert q[0].year == 2025
