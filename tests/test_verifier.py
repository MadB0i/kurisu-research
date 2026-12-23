"""Verifier tests: one per required failure mode, plus perfect cases."""

from pathlib import Path

from eval.verifier import compute_reward, load_tasks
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
