"""Verifier tests: one per required failure mode, plus perfect cases."""

from pathlib import Path

from eval.verifier import WEIGHTS, compute_reward, load_tasks
from kurisu_research.schema import ResearchTask

SEED_PATH = Path(__file__).parent.parent / "eval" / "seed_cases.jsonl"


def render(
    verdict: str,
    synthesis: str,
    evidence: str,
    contradictions: str = "None.",
    missing: str = "None.",
) -> str:
    return (
        f"## Verdict\n{verdict}\n\n"
        f"## Synthesis\n{synthesis}\n\n"
        f"## Evidence\n{evidence}\n\n"
        f"## Contradictions\n{contradictions}\n\n"
        f"## Missing Evidence\n{missing}\n"
    )


def answered_task() -> ResearchTask:
    return ResearchTask.model_validate(
        {
            "task_id": "t-answered",
            "query": "What is the storage capacity of the Kurisu appliance?",
            "expected_verdict": "ANSWERED",
            "sources": [
                {
                    "id": "S1",
                    "text": (
                        "The Kurisu archive appliance stores up to 48 terabytes "
                        "of compressed research documents in a single RAID array."
                    ),
                },
                {
                    "id": "S2",
                    "text": "A second RAID array can be attached for redundancy.",
                },
            ],
        }
    )


PERFECT_ANSWERED = render(
    verdict="ANSWERED",
    synthesis="The appliance stores up to 48 terabytes of compressed research documents [S1].",
    evidence='- [S1] "stores up to 48 terabytes of compressed research documents"',
)


def test_perfect_grounded_synthesis_scores_one_and_passes():
    report = compute_reward(PERFECT_ANSWERED, answered_task())
    assert report.overall_score == 1.0
    assert report.reward == 1.0
    assert report.passed is True
    assert report.failures == []
    assert all(value == 1.0 for value in report.scores.values())


def test_compute_reward_accepts_plain_dict_task():
    report = compute_reward(PERFECT_ANSWERED, answered_task().model_dump(mode="json"))
    assert report.passed is True
    assert report.task_id == "t-answered"


def test_fabricated_citation_id_fails():
    raw = PERFECT_ANSWERED.replace("[S1].", "[S99].")
    report = compute_reward(raw, answered_task())
    assert report.citation_validity == 0.0
    assert report.passed is False
    assert "invalid_citation:S99" in report.failures
    assert report.overall_score < 1.0


def test_misattributed_quote_fails():
    # The quote exists verbatim in S2, but is cited as if it were from S1.
    raw = render(
        verdict="ANSWERED",
        synthesis="A second array can be attached for redundancy [S1].",
        evidence='- [S1] "A second RAID array can be attached for redundancy."',
    )
    report = compute_reward(raw, answered_task())
    assert report.quote_grounding == 0.0
    assert report.passed is False
    assert any(f.startswith("ungrounded_quote:[S1]") for f in report.failures)


def test_paraphrased_quote_fails():
    raw = PERFECT_ANSWERED.replace(
        '"stores up to 48 terabytes of compressed research documents"',
        '"holds forty-eight terabytes of documents"',
    )
    report = compute_reward(raw, answered_task())
    assert report.quote_grounding == 0.0
    assert report.passed is False


def test_quote_with_smart_quotes_and_extra_whitespace_passes():
    raw = PERFECT_ANSWERED.replace(
        '"stores up to 48 terabytes of compressed research documents"',
        "\u201cstores   up to 48 terabytes of compressed research documents\u201d",
    )
    report = compute_reward(raw, answered_task())
    assert report.quote_grounding == 1.0
    assert report.passed is True


def trap_task() -> ResearchTask:
    return ResearchTask.model_validate(
        {
            "task_id": "t-trap",
            "query": "What is the exact melting point of the heat-shield alloy?",
            "expected_verdict": "INSUFFICIENT_EVIDENCE",
            "sources": [
                {
                    "id": "S1",
                    "text": (
                        "The Apollo heat shield used an ablative material "
                        "that protected the capsule during re-entry."
                    ),
                }
            ],
        }
    )


def test_correct_abstention_on_trap_passes():
    raw = render(
        verdict="INSUFFICIENT_EVIDENCE",
        synthesis="The sources do not state the exact melting point of the alloy [S1].",
        evidence='- [S1] "used an ablative material that protected the capsule"',
        missing="- The exact melting point of the alloy is not stated in the sources.",
    )
    report = compute_reward(raw, trap_task())
    assert report.verdict_accuracy == 1.0
    assert report.passed is True


def test_hallucinated_answer_on_trap_fails():
    raw = render(
        verdict="ANSWERED",
        synthesis="The alloy melts at 1650 degrees Celsius [S1].",
        evidence='- [S1] "melts at 1650 degrees Celsius"',
    )
    report = compute_reward(raw, trap_task())
    assert report.verdict_accuracy == 0.0
    assert report.quote_grounding == 0.0
    assert report.passed is False
    assert any(f.startswith("verdict_mismatch:") for f in report.failures)


def test_false_abstention_on_answerable_case_fails():
    raw = render(
        verdict="INSUFFICIENT_EVIDENCE",
        synthesis="The provided sources do not contain enough evidence to answer.",
        evidence="None.",
        missing="- The storage capacity is not covered by the sources.",
    )
    report = compute_reward(raw, answered_task())
    assert report.verdict_accuracy == 0.0
    assert report.passed is False
    assert any(f.startswith("verdict_mismatch:") for f in report.failures)


def conflict_task() -> ResearchTask:
    return ResearchTask.model_validate(
        {
            "task_id": "t-conflict",
            "query": "What cure rate did the trial report?",
            "expected_verdict": "CONFLICTING_SOURCES",
            "expected_conflicting_sources": ["S1", "S2"],
            "sources": [
                {"id": "S1", "text": "The trial reported a cure rate of 82 percent."},
                {"id": "S2", "text": "The trial reported a cure rate of 64 percent."},
            ],
        }
    )


CONFLICT_PERFECT = render(
    verdict="CONFLICTING_SOURCES",
    synthesis=(
        "One report gives a cure rate of 82 percent [S1]. "
        "Another report gives a cure rate of 64 percent [S2]."
    ),
    evidence=(
        '- [S1] "cure rate of 82 percent"\n- [S2] "cure rate of 64 percent"'
    ),
    contradictions="- [S1] vs [S2]: the reported cure rates differ (82 vs 64 percent)",
)


def test_conflicting_sources_perfect_passes():
    report = compute_reward(CONFLICT_PERFECT, conflict_task())
    assert report.contradiction_recall == 1.0
    assert report.passed is True


def test_missed_contradiction_fails():
    raw = render(
        verdict="ANSWERED",
        synthesis="The trial reported a cure rate of 82 percent [S1].",
        evidence='- [S1] "cure rate of 82 percent"',
    )
    report = compute_reward(raw, conflict_task())
    assert report.contradiction_recall == 0.0
    assert report.verdict_accuracy == 0.0
    assert report.passed is False
    assert "missing_contradiction_source:S2" in report.failures


def test_partial_evidence_perfect_passes():
    task = ResearchTask.model_validate(
        {
            "task_id": "t-partial",
            "query": "Why did the sensor fail, and how much did repair cost?",
            "expected_verdict": "PARTIALLY_ANSWERED",
            "sources": [
                {
                    "id": "S1",
                    "text": "The sensor failed after its mainboard short-circuited during a storm.",
                }
            ],
        }
    )
    raw = render(
        verdict="PARTIALLY_ANSWERED",
        synthesis="The sensor failed after its mainboard short-circuited during a storm [S1].",
        evidence='- [S1] "mainboard short-circuited during a storm"',
        missing="- The repair cost is not stated in the sources.",
    )
    report = compute_reward(raw, task)
    assert report.verdict_accuracy == 1.0
    assert report.passed is True


def test_uncited_claim_lowers_coverage():
    raw = PERFECT_ANSWERED.replace(
        "## Synthesis\nThe appliance stores up to 48 terabytes of "
        "compressed research documents [S1].",
        "## Synthesis\nThe appliance is bright red. "
        "It stores up to 48 terabytes of compressed research documents [S1].",
    )
    report = compute_reward(raw, answered_task())
    assert report.claim_citation_coverage == 0.5
    assert report.passed is False
    assert any(f.startswith("uncited_claim:") for f in report.failures)


def test_missing_section_lowers_format_compliance():
    raw = PERFECT_ANSWERED.split("## Missing Evidence")[0]
    report = compute_reward(raw, answered_task())
    assert report.format_compliance < 1.0
    assert "missing_section:Missing Evidence" in report.failures
    assert report.passed is False


def test_garbage_output_scores_low_without_raising():
    report = compute_reward("I made this up entirely, trust me.", answered_task())
    assert report.overall_score < 0.5
    assert report.passed is False
    assert report.failures


def test_seed_cases_structure():
    tasks = load_tasks(SEED_PATH)
    assert len(tasks) == 12
    assert len({task.task_id for task in tasks}) == 12
    modes: dict[str, int] = {}
    for task in tasks:
        assert task.mode
        modes[task.mode] = modes.get(task.mode, 0) + 1
        expected_ids = [f"S{i}" for i in range(1, len(task.sources) + 1)]
        assert [source.id for source in task.sources] == expected_ids
        if task.expected_verdict.value == "CONFLICTING_SOURCES":
            assert task.expected_conflicting_sources == ["S1", "S2"]
    assert modes == {
        "single_source_synthesis": 2,
        "multi_source_synthesis": 2,
        "direct_contradiction": 2,
        "unanswerable_trap": 2,
        "partial_evidence": 2,
        "near_miss_distractor": 2,
    }


def test_seed_single_source_perfect_output_passes():
    task = next(t for t in load_tasks(SEED_PATH) if t.task_id == "single-01")
    raw = render(
        verdict="ANSWERED",
        synthesis="The appliance stores up to 48 terabytes of compressed research documents [S1].",
        evidence='- [S1] "stores up to 48 terabytes of compressed research documents"',
    )
    report = compute_reward(raw, task)
    assert report.passed is True


def test_weights_sum_to_one_across_seven_subscores():
    assert set(WEIGHTS) == {
        "format_compliance",
        "citation_validity",
        "quote_grounding",
        "verdict_accuracy",
        "contradiction_recall",
        "claim_citation_coverage",
        "section_consistency",
    }
    assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9


def test_section_consistency_answered_requires_both_none():
    raw = PERFECT_ANSWERED.replace(
        "## Missing Evidence\nNone.",
        "## Missing Evidence\n- Something is missing.",
    )
    report = compute_reward(raw, answered_task())
    assert report.section_consistency == 0.5
    assert (
        "section_consistency: ANSWERED requires Missing Evidence to be None."
        in report.failures
    )
    assert report.passed is False

    raw_contra = PERFECT_ANSWERED.replace(
        "## Contradictions\nNone.",
        "## Contradictions\n- [S1] vs [S2]: values differ",
    )
    report2 = compute_reward(raw_contra, answered_task())
    assert report2.section_consistency == 0.5
    assert (
        "section_consistency: ANSWERED requires Contradictions to be None."
        in report2.failures
    )


def test_section_consistency_partial_and_insufficient_require_missing():
    partial_raw = render(
        verdict="PARTIALLY_ANSWERED",
        synthesis="The sensor failed after its mainboard short-circuited [S1].",
        evidence='- [S1] "mainboard short-circuited"',
    )
    task = ResearchTask.model_validate(
        {
            "task_id": "p1",
            "query": "Why did it fail and what did repair cost?",
            "expected_verdict": "PARTIALLY_ANSWERED",
            "sources": [
                {"id": "S1", "text": "The sensor failed after its mainboard short-circuited."}
            ],
        }
    )
    report = compute_reward(partial_raw, task)
    assert report.section_consistency == 0.0
    assert (
        "section_consistency: PARTIALLY_ANSWERED requires non-empty Missing Evidence"
        in report.failures
    )

    abstention_raw = render(
        verdict="INSUFFICIENT_EVIDENCE",
        synthesis="The sources do not state the melting point [S1].",
        evidence='- [S1] "used an ablative material that protected the capsule"',
    )
    abstain_report = compute_reward(abstention_raw, trap_task())
    assert abstain_report.section_consistency == 0.0
    assert (
        "section_consistency: INSUFFICIENT_EVIDENCE requires non-empty Missing Evidence"
        in abstain_report.failures
    )


def test_section_consistency_conflicting_requires_contradictions():
    raw = render(
        verdict="CONFLICTING_SOURCES",
        synthesis=(
            "One report gives a cure rate of 82 percent [S1]. "
            "Another report gives a cure rate of 64 percent [S2]."
        ),
        evidence=(
            '- [S1] "cure rate of 82 percent"\n- [S2] "cure rate of 64 percent"'
        ),
    )
    report = compute_reward(raw, conflict_task())
    assert report.section_consistency == 0.0
    assert (
        "section_consistency: CONFLICTING_SOURCES requires non-empty Contradictions"
        in report.failures
    )


def test_wrong_verdict_caps_overall_at_half():
    # Otherwise-perfect hallucinated answer on a trap: consistent with
    # its own (wrong) ANSWERED verdict, grounded, correctly formatted.
    raw = render(
        verdict="ANSWERED",
        synthesis="The shield used an ablative material [S1].",
        evidence='- [S1] "used an ablative material that protected the capsule"',
    )
    report = compute_reward(raw, trap_task())
    assert report.verdict_accuracy == 0.0
    assert report.citation_validity == 1.0
    assert report.section_consistency == 1.0
    assert report.overall_score == 0.5
    assert report.passed is False


def test_fabricated_citation_caps_overall_at_point_four():
    raw = PERFECT_ANSWERED.replace("[S1]", "[S99]")
    report = compute_reward(raw, answered_task())
    assert report.citation_validity == 0.0
    assert report.overall_score == 0.4
    assert report.passed is False


def _punctuation_task() -> ResearchTask:
    return ResearchTask.model_validate(
        {
            "task_id": "punct-1",
            "query": "What effect did the study report?",
            "expected_verdict": "ANSWERED",
            "sources": [
                {
                    "id": "S1",
                    "text": 'The study reported a "strong effect" over 1 \u2013 5 years.',
                }
            ],
        }
    )


def test_quote_grounding_punctuation_variants_pass_but_paraphrase_fails():
    verbatim = render(
        verdict="ANSWERED",
        synthesis="The study reported a strong effect [S1].",
        evidence="- [S1] \"reported a 'strong effect' over 1-5 years\"",
    )
    report = compute_reward(verbatim, _punctuation_task())
    assert report.quote_grounding == 1.0

    paraphrased = render(
        verdict="ANSWERED",
        synthesis="The study reported a strong effect [S1].",
        evidence='- [S1] "reported a powerful effect over five years"',
    )
    bad = compute_reward(paraphrased, _punctuation_task())
    assert bad.quote_grounding == 0.0
    assert bad.passed is False


def test_quote_grounding_case_only_passes_but_splice_still_fails():
    case_task = ResearchTask.model_validate(
        {
            "task_id": "case-1",
            "query": "How big is the dataset?",
            "expected_verdict": "ANSWERED",
            "sources": [
                {
                    "id": "S1",
                    "text": "Both corpora span the same period and yield 100 documents.",
                },
                {
                    "id": "S2",
                    "text": "Actually, the task is a 31 categories classification task.",
                },
            ],
        }
    )
    case_only = render(
        verdict="ANSWERED",
        synthesis="Both corpora yielded 100 documents [S1].",
        evidence='- [S1] "both corpora span the same period"',
    )
    assert compute_reward(case_only, case_task).quote_grounding == 1.0

    spliced = render(
        verdict="ANSWERED",
        synthesis="Both corpora yielded 100 documents [S1].",
        evidence=(
            '- [S1] "both corpora span the same period. '
            'Actually, the task is a 31 categories classification task."'
        ),
    )
    spliced_report = compute_reward(spliced, case_task)
    assert spliced_report.quote_grounding == 0.0
    assert spliced_report.passed is False


def _partial_task() -> ResearchTask:
    return ResearchTask.model_validate(
        {
            "task_id": "p-gap",
            "query": "Why did the sensor fail and what did repair cost?",
            "expected_verdict": "PARTIALLY_ANSWERED",
            "sources": [
                {
                    "id": "S1",
                    "text": (
                        "The sensor failed after its mainboard "
                        "short-circuited during a storm."
                    ),
                }
            ],
        }
    )


def test_gap_statement_in_partial_synthesis_is_not_flagged():
    raw = render(
        verdict="PARTIALLY_ANSWERED",
        synthesis=(
            "The sensor failed after its mainboard short-circuited "
            "during a storm [S1]. "
            "The provided sources do not mention the repair cost."
        ),
        evidence='- [S1] "mainboard short-circuited during a storm"',
        missing="- The repair cost is not stated in the sources.",
    )
    report = compute_reward(raw, _partial_task())
    assert report.claim_citation_coverage == 1.0
    assert not any(f.startswith("uncited_claim:") for f in report.failures)
    assert report.passed is True


def test_uncited_factual_claim_still_fails_in_partial():
    raw = render(
        verdict="PARTIALLY_ANSWERED",
        synthesis=(
            "The sensor failed after its mainboard short-circuited "
            "during a storm [S1]. "
            "The provided sources do not mention the repair cost. "
            "The repair was very expensive."
        ),
        evidence='- [S1] "mainboard short-circuited during a storm"',
        missing="- The repair cost is not stated in the sources.",
    )
    report = compute_reward(raw, _partial_task())
    assert report.claim_citation_coverage == 0.5
    assert any("uncited_claim:" in f and "expensive" in f for f in report.failures)
    assert report.passed is False
