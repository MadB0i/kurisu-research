"""Deterministic programmatic verifier (no LLM-as-a-judge).

One scorer serves two roles:
- the benchmark evaluator (sub-scores + ``passed`` gate), and
- the verifiable reward for GRPO/RLVR training (``compute_reward``,
  whose ``VerificationReport.reward`` is the weighted overall score).

All checks are strict string/section operations. Malformed model output
gets a low score and structured failure reasons; it never raises.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

from eval.parser import (
    REQUIRED_SECTIONS,
    extract_citations,
    normalize_for_comparison,
    parse_output,
)
from kurisu_research.schema import ResearchOutput, ResearchTask, Verdict, VerificationReport

# Weights sum strictly to 1.0 across all 7 sub-scores. `passed`
# additionally requires every sub-score == 1.0 (zero-hallucination
# gate); overall_score is capped at 0.50 for a wrong verdict and at
# 0.40 for fabricated citations (see score_output).
WEIGHTS: dict[str, float] = {
    "format_compliance": 0.10,
    "citation_validity": 0.20,
    "quote_grounding": 0.20,
    "verdict_accuracy": 0.20,
    "contradiction_recall": 0.10,
    "claim_citation_coverage": 0.10,
    "section_consistency": 0.10,
}

_CHECKED_SECTIONS = ("Synthesis", "Evidence", "Contradictions", "Missing Evidence")


def split_claims(synthesis: str) -> list[str]:
    """Split Synthesis into sentence-like claims (paragraph, then sentence)."""
    claims: list[str] = []
    for paragraph in re.split(r"\n\s*\n", synthesis.strip()):
        joined = " ".join(line.strip().lstrip("-* ").strip() for line in paragraph.splitlines())
        joined = joined.strip()
        if not joined:
            continue
        claims.extend(part.strip() for part in re.split(r"(?<=[.!?])\s+", joined) if part.strip())
    return claims


def _coerce_task(task: ResearchTask | Mapping[str, object]) -> ResearchTask:
    if isinstance(task, ResearchTask):
        return task
    return ResearchTask.model_validate(dict(task))


def _format_score(parsed: ResearchOutput, failures: list[str]) -> float:
    unique = set(parsed.sections_present)
    for name in REQUIRED_SECTIONS:
        if name not in unique:
            failures.append(f"missing_section:{name}")
    if unique == set(REQUIRED_SECTIONS) and not parsed.sections_in_order:
        failures.append("sections_out_of_order")
    severe = any(
        error.startswith(
            ("preamble_before_first_section", "unknown_section:", "duplicate_section:")
        )
        for error in parsed.parse_errors
    )
    for error in parsed.parse_errors:
        if error.startswith(
            (
                "preamble_before_first_section",
                "unknown_section:",
                "duplicate_section:",
                "invalid_verdict:",
                "verdict_section_extra_content",
            )
        ):
            failures.append(error)
            severe = severe or not error.startswith(
                ("invalid_verdict:", "verdict_section_extra_content")
            )
    score = 0.15 * len(unique)
    if parsed.sections_in_order:
        score += 0.15
    if parsed.verdict is not None:
        score += 0.10
    if severe or len(unique) < len(REQUIRED_SECTIONS) or not parsed.sections_in_order:
        score = min(score, 0.85)
    return round(max(0.0, min(1.0, score)), 6)


def _citation_score(
    parsed: ResearchOutput, valid_ids: set[str], failures: list[str]
) -> float:
    refs: list[str] = []
    for section in _CHECKED_SECTIONS:
        refs.extend(extract_citations(parsed.sections_raw.get(section, "")))
    invalid = [ref for ref in refs if ref not in valid_ids]
    for ref in dict.fromkeys(invalid):
        failures.append(f"invalid_citation:{ref}")
    # Zero tolerance: any invented source id fails this sub-score outright.
    return 0.0 if invalid else 1.0


def _quote_score(
    parsed: ResearchOutput,
    task: ResearchTask,
    failures: list[str],
) -> float:
    expected = task.expected_verdict
    if not parsed.evidence:
        if expected is Verdict.INSUFFICIENT_EVIDENCE and parsed.verdict is expected:
            return 1.0
        failures.append("missing_evidence_quotes")
        return 0.0
    sources = {source.id: normalize_for_comparison(source.text) for source in task.sources}
    grounded = 0
    for item in parsed.evidence:
        quote = normalize_for_comparison(item.quote)
        source_text = sources.get(item.source_id)
        if quote and source_text is not None and quote in source_text:
            grounded += 1
        else:
            failures.append(f'ungrounded_quote:[{item.source_id}] "{item.quote}"')
    return round(grounded / len(parsed.evidence), 6)


def _contradiction_score(
    parsed: ResearchOutput, task: ResearchTask, failures: list[str]
) -> float:
    cited = set(extract_citations(parsed.contradictions_raw))
    for item in parsed.contradictions:
        cited.update(item.source_ids)
    expected_ids = task.expected_conflicting_sources
    if not expected_ids:
        if task.expected_verdict is Verdict.CONFLICTING_SOURCES:
            score = 1.0 if len(cited & task.source_ids) >= 2 else 0.0
            if score == 0.0:
                failures.append("missing_contradiction_sources")
            return score
        return 1.0
    found = [source_id for source_id in expected_ids if source_id in cited]
    for source_id in expected_ids:
        if source_id not in cited:
            failures.append(f"missing_contradiction_source:{source_id}")
    return round(len(found) / len(expected_ids), 6)


_GAP_STATEMENT_RES = (
    re.compile(
        r"\bno\s+(information|mention|evidence|details?)\b[^.!?]*\b"
        r"(provided\s+)?sources?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(provided\s+)?sources?\s+(do\s+not|does\s+not|did\s+not|"
        r"don't|doesn't)\s+(mention|specify|provide|state|include|cover|"
        r"address|contain|report|describe)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(can\s*not|cannot|could\s+not|couldn't)\s+be\s+determined\b"
        r"[^.!?]*\b(provided\s+)?sources?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bnot\s+(mentioned|specified|provided|stated|covered)\s+in\s+"
        r"(the\s+)?(provided\s+)?sources?\b",
        re.IGNORECASE,
    ),
)


def _is_gap_statement(claim: str) -> bool:
    """True for explicit missing-evidence sentences (not factual claims)."""
    return any(pattern.search(claim) for pattern in _GAP_STATEMENT_RES)


def _coverage_score(
    parsed: ResearchOutput,
    task: ResearchTask,
    valid_ids: set[str],
    failures: list[str],
) -> float:
    correct_abstention = (
        task.expected_verdict is Verdict.INSUFFICIENT_EVIDENCE
        and parsed.verdict is Verdict.INSUFFICIENT_EVIDENCE
    )
    if correct_abstention or (parsed.abstained and task.expected_verdict is None):
        return 1.0
    claims = split_claims(parsed.synthesis)
    if not claims:
        failures.append("missing_synthesis_claims")
        return 0.0
    # Explicit gap statements in PARTIALLY_ANSWERED / INSUFFICIENT_EVIDENCE
    # syntheses are abstention language, not factual claims: they are
    # exempt from citation coverage (all other claims stay strict).
    if parsed.verdict in (Verdict.PARTIALLY_ANSWERED, Verdict.INSUFFICIENT_EVIDENCE):
        claims = [c for c in claims if not _is_gap_statement(c)]
        if not claims:
            return 1.0
    cited = 0
    for claim in claims:
        if any(ref in valid_ids for ref in extract_citations(claim)):
            cited += 1
        else:
            failures.append(f"uncited_claim:{claim[:80]}")
    return round(cited / len(claims), 6)


def _section_consistency_score(
    parsed: ResearchOutput, failures: list[str]
) -> float:
    """Verdict-vs-sections consistency (Missing Evidence / Contradictions)."""
    verdict = parsed.verdict
    if verdict is None:
        failures.append("section_consistency: missing or invalid verdict")
        return 0.0
    checks: list[tuple[bool, str]] = []
    if verdict in (Verdict.PARTIALLY_ANSWERED, Verdict.INSUFFICIENT_EVIDENCE):
        non_empty = bool(parsed.missing_evidence) and not parsed.missing_evidence_is_none
        checks.append(
            (
                non_empty,
                f"section_consistency: {verdict.value} requires non-empty "
                "Missing Evidence",
            )
        )
    elif verdict is Verdict.ANSWERED:
        checks.append(
            (
                parsed.contradictions_is_none and not parsed.contradictions,
                "section_consistency: ANSWERED requires Contradictions to be None.",
            )
        )
        checks.append(
            (
                parsed.missing_evidence_is_none and not parsed.missing_evidence,
                "section_consistency: ANSWERED requires Missing Evidence to be None.",
            )
        )
    elif verdict is Verdict.CONFLICTING_SOURCES:
        checks.append(
            (
                len(parsed.contradictions) >= 1,
                "section_consistency: CONFLICTING_SOURCES requires non-empty "
                "Contradictions",
            )
        )
    passed_checks = 0
    for ok, failure in checks:
        if ok:
            passed_checks += 1
        else:
            failures.append(failure)
    return round(passed_checks / len(checks), 6) if checks else 1.0


def score_output(parsed: ResearchOutput, task: ResearchTask) -> VerificationReport:
    """Score an already-parsed output against a task."""
    failures: list[str] = []

    format_compliance = _format_score(parsed, failures)
    citation_validity = _citation_score(parsed, task.source_ids, failures)
    quote_grounding = _quote_score(parsed, task, failures)

    if task.expected_verdict is None:
        verdict_accuracy = 1.0
    elif parsed.verdict is task.expected_verdict:
        verdict_accuracy = 1.0
    else:
        verdict_accuracy = 0.0
        got = parsed.verdict.value if parsed.verdict is not None else "INVALID"
        failures.append(f"verdict_mismatch:expected_{task.expected_verdict.value}_got_{got}")

    contradiction_recall = _contradiction_score(parsed, task, failures)
    claim_citation_coverage = _coverage_score(parsed, task, task.source_ids, failures)
    section_consistency = _section_consistency_score(parsed, failures)

    sub_scores = {
        "format_compliance": format_compliance,
        "citation_validity": citation_validity,
        "quote_grounding": quote_grounding,
        "verdict_accuracy": verdict_accuracy,
        "contradiction_recall": contradiction_recall,
        "claim_citation_coverage": claim_citation_coverage,
        "section_consistency": section_consistency,
    }
    overall = round(sum(WEIGHTS[name] * value for name, value in sub_scores.items()), 6)
    # Prevent inflated scores: a wrong verdict can never exceed 0.50,
    # and fabricated citations cap the score at 0.40.
    if verdict_accuracy < 1.0:
        overall = min(overall, 0.50)
    if citation_validity < 1.0:
        overall = min(overall, 0.40)
    passed = all(value == 1.0 for value in sub_scores.values())
    return VerificationReport(
        task_id=task.task_id,
        overall_score=overall,
        passed=passed,
        failures=failures,
        **sub_scores,
    )


def compute_reward(
    raw_output: str, task: ResearchTask | Mapping[str, object]
) -> VerificationReport:
    """Single entry point for evaluation and GRPO/RLVR reward.

    Parses ``raw_output`` strictly and scores it against ``task``.
    Returns a VerificationReport: use ``.reward`` (0.0-1.0) as the
    training reward and ``.passed``/``.failures`` for evaluation.
    """
    return score_output(parse_output(raw_output), _coerce_task(task))


def load_tasks(path: str | Path) -> list[ResearchTask]:
    """Load ResearchTasks from a .jsonl seed-case file (one task per line)."""
    tasks: list[ResearchTask] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            tasks.append(ResearchTask.model_validate(json.loads(line)))
    return tasks


# Alias: seed cases are tasks with expected verdicts attached.
load_seed_cases = load_tasks
