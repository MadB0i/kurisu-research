"""Parser tests for the strict Research Output Contract."""

from eval.parser import extract_citations, normalize_for_comparison, parse_output
from kurisu_research.schema import Verdict

PERFECT = """\
## Verdict
ANSWERED

## Synthesis
The appliance stores up to 48 terabytes of compressed research documents [S1].

## Evidence
- [S1] "stores up to 48 terabytes of compressed research documents"

## Contradictions
None.

## Missing Evidence
None.
"""


def test_parse_perfect_output():
    parsed = parse_output(PERFECT)
    assert parsed.verdict is Verdict.ANSWERED
    assert parsed.abstained is False
    assert parsed.sections_present == [
        "Verdict",
        "Synthesis",
        "Evidence",
        "Contradictions",
        "Missing Evidence",
    ]
    assert parsed.sections_in_order is True
    assert parsed.parse_errors == []
    assert "[S1]" in parsed.synthesis
    assert len(parsed.evidence) == 1
    assert parsed.evidence[0].source_id == "S1"
    assert parsed.evidence[0].quote == (
        "stores up to 48 terabytes of compressed research documents"
    )
    assert parsed.contradictions == []
    assert parsed.contradictions_is_none is True
    assert parsed.missing_evidence == []
    assert parsed.missing_evidence_is_none is True


def test_parse_smart_quoted_evidence():
    raw = PERFECT.replace(
        '"stores up to 48 terabytes of compressed research documents"',
        "\u201cstores up to 48 terabytes\u201d",
    )
    parsed = parse_output(raw)
    assert parsed.evidence[0].quote == "stores up to 48 terabytes"
    assert parsed.parse_errors == []


def test_parse_contradipitations_and_missing_evidence():
    raw = PERFECT.replace(
        "## Contradictions\nNone.",
        "## Contradictions\n- [S1] vs [S2]: the reported cure rates differ",
    ).replace(
        "## Missing Evidence\nNone.",
        "## Missing Evidence\n- The repair cost is not stated.",
    )
    parsed = parse_output(raw)
    assert parsed.contradictions_is_none is False
    assert len(parsed.contradictions) == 1
    assert parsed.contradictions[0].source_ids == ["S1", "S2"]
    assert "cure rates differ" in parsed.contradictions[0].description
    assert parsed.missing_evidence == ["The repair cost is not stated."]


def test_parse_missing_section():
    raw = PERFECT.split("## Missing Evidence")[0]
    parsed = parse_output(raw)
    assert "Missing Evidence" not in parsed.sections_present
    assert len(parsed.sections_present) == 4


def test_parse_out_of_order_sections():
    raw = """\
## Synthesis
Some claim [S1].

## Verdict
ANSWERED

## Evidence
- [S1] "exact quote"

## Contradictions
None.

## Missing Evidence
None.
"""
    parsed = parse_output(raw)
    assert parsed.sections_in_order is False
    assert parsed.verdict is Verdict.ANSWERED


def test_parse_invalid_verdict_is_recorded_not_raised():
    parsed = parse_output(PERFECT.replace("ANSWERED", "MAYBE"))
    assert parsed.verdict is None
    assert parsed.verdict_raw == "MAYBE"
    assert "invalid_verdict:MAYBE" in parsed.parse_errors


def test_parse_malformed_evidence_line():
    raw = PERFECT.replace(
        '- [S1] "stores up to 48 terabytes of compressed research documents"',
        "- [S1] stores up to 48 terabytes (no quotes)",
    )
    parsed = parse_output(raw)
    assert parsed.evidence == []
    assert any(e.startswith("malformed_evidence_line:") for e in parsed.parse_errors)


def test_parse_preamble_is_recorded():
    parsed = parse_output("Here is my answer:\n" + PERFECT)
    assert "preamble_before_first_section" in parsed.parse_errors


def test_parse_empty_and_garbage_do_not_raise():
    assert parse_output("").verdict is None
    garbage = parse_output("no headings here")
    assert garbage.verdict is None
    assert garbage.synthesis == ""


def test_extract_citations():
    assert extract_citations("Claim [S1] and [S12][S2], not [S1].") == [
        "S1",
        "S12",
        "S2",
        "S1",
    ]
    assert extract_citations("no citations") == []


def test_normalize_for_comparison():
    # All quote variants collapse to a straight single quote.
    assert normalize_for_comparison("  a\u201d  b\n c\u2019d ") == "a' b c'd"
    assert normalize_for_comparison('say "hi" and \u201chello\u201d') == "say 'hi' and 'hello'"
    # Dash variants unify; spaces around digit dashes are removed.
    assert normalize_for_comparison("over 1 \u2013 5 years") == "over 1-5 years"
    assert normalize_for_comparison("over 1 \u20145 years") == "over 1-5 years"
    assert normalize_for_comparison("well - known") == "well - known"
    # Case-insensitive: first-letter capitalization differences still match.
    assert normalize_for_comparison("Both Corpora Span") == "both corpora span"
