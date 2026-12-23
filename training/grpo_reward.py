"""Pure-Python GRPO/RLVR reward functions (100% CPU-testable).

Wraps eval.verifier.compute_reward into TRL GRPOTrainer-compatible
callables accepting ``(completions, task=..., **kwargs)`` where
completions are plain strings or conversational message lists.
All rewards map verifier sub-scores to [-1, 1]; fabricated citations
and trap hallucinations draw explicit heavy penalties so RL strongly
eliminates them. No GPU/ML imports.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from data.corpora import extract_task
from eval.parser import parse_output
from eval.run_benchmark import strip_think_blocks
from eval.verifier import compute_reward
from kurisu_research.prompts import build_messages
from kurisu_research.schema import ResearchTask, Verdict, VerificationReport

__all__ = [
    "build_grpo_dataset_records",
    "format_and_structure_reward",
    "grounding_and_citation_reward",
    "kurisu_combined_reward",
    "verdict_and_contradiction_reward",
]

_FABRICATED_PENALTY = -0.5
_TRAP_PENALTY = -0.5
_THINK_PENALTY = -0.3
_CRITICAL_COMBINED_PENALTY = -0.5


def _extract_text(completion: Any) -> str:
    """Assistant text from a plain string or conversational messages."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Mapping):
        if completion.get("role") == "assistant":
            return str(completion.get("content", ""))
        return ""
    if isinstance(completion, Sequence):
        for message in reversed(list(completion)):
            if isinstance(message, Mapping) and message.get("role") == "assistant":
                return str(message.get("content", ""))
        return ""
    return str(completion)


def _coerce_tasks(
    tasks: Any, count: int
) -> list[ResearchTask | None]:
    if tasks is None:
        return [None] * count
    if isinstance(tasks, ResearchTask):
        return [tasks] * count
    if isinstance(tasks, Mapping):
        task = ResearchTask.model_validate(tasks)
        return [task] * count
    if isinstance(tasks, Sequence) and not isinstance(tasks, str):
        items = list(tasks)
        if len(items) == count:
            return [
                item
                if isinstance(item, ResearchTask)
                else ResearchTask.model_validate(item)
                if isinstance(item, Mapping)
                else None
                for item in items
            ]
        if len(items) == 1:
            return _coerce_tasks(items[0], count)
    return [None] * count


def _score_one(
    text: str,
    task: ResearchTask | None,
    *,
    strip_think: bool,
    enable_thinking: bool,
) -> tuple[VerificationReport | None, str, bool]:
    think_leaked = False
    if strip_think:
        text, _, _ = strip_think_blocks(text)
    elif not enable_thinking and "<think>" in text.lower():
        think_leaked = True
    report = compute_reward(text, task) if task is not None else None
    return report, text, think_leaked


def _to_signed(raw: float) -> float:
    return max(-1.0, min(1.0, 2.0 * raw - 1.0))


def _is_trap_hallucination(
    report: VerificationReport | None, predicted: Verdict | None, task: ResearchTask | None
) -> bool:
    return bool(
        task is not None
        and task.expected_verdict is Verdict.INSUFFICIENT_EVIDENCE
        and predicted in (Verdict.ANSWERED, Verdict.PARTIALLY_ANSWERED)
    )


def _is_false_abstention(
    predicted: Verdict | None, task: ResearchTask | None
) -> bool:
    return bool(
        task is not None
        and task.expected_verdict is Verdict.ANSWERED
        and predicted is Verdict.INSUFFICIENT_EVIDENCE
    )


def _components(
    text: str,
    task: ResearchTask | None,
    *,
    strip_think: bool,
    enable_thinking: bool,
) -> tuple[float, float, float, bool]:
    """Return (format, grounding, verdict, think_leaked) each in [-1, 1]."""
    report, scored_text, think_leaked = _score_one(
        text, task, strip_think=strip_think, enable_thinking=enable_thinking
    )
    if report is None:
        return -1.0, -1.0, -1.0, think_leaked
    predicted = parse_output(scored_text).verdict

    # Format reward explicitly includes section_consistency so GRPO
    # cannot game verdict headers with inconsistent sections.
    format_raw = 0.6 * report.format_compliance + 0.4 * report.section_consistency
    format_component = _to_signed(format_raw)

    grounding_raw = (
        0.35 * report.citation_validity
        + 0.35 * report.quote_grounding
        + 0.30 * report.claim_citation_coverage
    )
    fabricated = report.citation_validity < 1.0
    if fabricated:
        grounding_raw += _FABRICATED_PENALTY
    grounding_component = _to_signed(max(-0.5, min(1.0, grounding_raw)))

    verdict_raw = 0.65 * report.verdict_accuracy + 0.35 * report.contradiction_recall
    if _is_trap_hallucination(report, predicted, task) or _is_false_abstention(
        predicted, task
    ):
        verdict_raw += _TRAP_PENALTY
    verdict_component = _to_signed(max(-0.5, min(1.0, verdict_raw)))
    return format_component, grounding_component, verdict_component, think_leaked


def _reward_list(
    completions: Sequence[Any],
    kwargs: Mapping[str, Any],
    component_index: int,
    *,
    strip_think: bool = False,
    enable_thinking: bool = False,
    combined: bool = False,
) -> list[float]:
    tasks = _coerce_tasks(
        kwargs.get("task") if "task" in kwargs else kwargs.get("tasks"), len(completions)
    )
    rewards: list[float] = []
    for completion, task in zip(completions, tasks, strict=False):
        text = _extract_text(completion)
        components = _components(
            text, task, strip_think=strip_think, enable_thinking=enable_thinking
        )
        if combined:
            value = 0.25 * components[0] + 0.45 * components[1] + 0.30 * components[2]
            report, _, _ = _score_one(
                text,
                task,
                strip_think=strip_think,
                enable_thinking=enable_thinking,
            )
            predicted = parse_output(
                strip_think_blocks(text)[0] if strip_think else text
            ).verdict
            critical = report is not None and (
                _is_trap_hallucination(report, predicted, task)
                or _is_false_abstention(predicted, task)
                or report.citation_validity < 1.0
            )
            if critical:
                value += _CRITICAL_COMBINED_PENALTY
            if components[3]:
                value += _THINK_PENALTY
            rewards.append(round(max(-1.0, min(1.0, value)), 6))
        else:
            value = components[component_index]
            if component_index == 1 and task is not None:
                report, _, _ = _score_one(
                    text,
                    task,
                    strip_think=strip_think,
                    enable_thinking=enable_thinking,
                )
                if report is not None and report.citation_validity < 1.0:
                    value = max(-1.0, value + _FABRICATED_PENALTY)
            if components[3] and component_index == 0:
                value = max(-1.0, value + _THINK_PENALTY)
            rewards.append(round(value, 6))
    return rewards


def format_and_structure_reward(
    completions: Sequence[Any],
    *,
    strip_think: bool = False,
    enable_thinking: bool = False,
    **kwargs: Any,
) -> list[float]:
    """Format + section-consistency reward (mapped, signed)."""
    return _reward_list(
        completions,
        kwargs,
        0,
        strip_think=strip_think,
        enable_thinking=enable_thinking,
    )


def grounding_and_citation_reward(
    completions: Sequence[Any],
    *,
    strip_think: bool = False,
    enable_thinking: bool = False,
    **kwargs: Any,
) -> list[float]:
    """Citation/quote ground-truth reward; fabricated [S#] draws -0.5."""
    return _reward_list(
        completions,
        kwargs,
        1,
        strip_think=strip_think,
        enable_thinking=enable_thinking,
    )


def verdict_and_contradiction_reward(
    completions: Sequence[Any],
    *,
    strip_think: bool = False,
    enable_thinking: bool = False,
    **kwargs: Any,
) -> list[float]:
    """Verdict/contradiction reward with trap + false-abstention penalty."""
    return _reward_list(
        completions,
        kwargs,
        2,
        strip_think=strip_think,
        enable_thinking=enable_thinking,
    )


def kurisu_combined_reward(
    completions: Sequence[Any],
    *,
    strip_think: bool = False,
    enable_thinking: bool = False,
    **kwargs: Any,
) -> list[float]:
    """Combined bounded [-1, 1] reward for GRPO/RLVR training."""
    return _reward_list(
        completions,
        kwargs,
        0,
        strip_think=strip_think,
        enable_thinking=enable_thinking,
        combined=True,
    )


REWARD_FUNCTIONS = [
    kurisu_combined_reward,
    format_and_structure_reward,
    grounding_and_citation_reward,
    verdict_and_contradiction_reward,
]


def build_grpo_dataset_records(
    rows_or_tasks: Sequence[Any] | str | Path,
) -> list[dict[str, Any]]:
    """Convert train_grpo.jsonl rows (or tasks / a path) to TRL-ready dicts.

    Each record is ``{"prompt": [system, user], "task": {ResearchTask}}``.
    """
    rows: list[Any]
    if isinstance(rows_or_tasks, (str, Path)):
        path = Path(rows_or_tasks)
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        rows = list(rows_or_tasks)
    records: list[dict[str, Any]] = []
    for row in rows:
        if isinstance(row, ResearchTask):
            task = row
            prompt = build_messages(task.query, list(task.sources))
        elif isinstance(row, Mapping):
            task = extract_task(row)
            messages = row.get("messages")
            if isinstance(messages, list) and messages:
                prompt = [dict(m) for m in messages if isinstance(m, Mapping)]
                # Drop any assistant turn: GRPO prompts are prompt-only.
                prompt = [m for m in prompt if m.get("role") != "assistant"]
            elif task is not None:
                prompt = build_messages(task.query, list(task.sources))
            else:
                continue
            if task is None:
                continue
        else:
            continue
        records.append({"prompt": prompt, "task": task.model_dump(mode="json")})
    return records


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Inspect GRPO dataset records.")
    parser.add_argument("--input", required=True, help="train_grpo.jsonl")
    args = parser.parse_args(argv)
    records = build_grpo_dataset_records(args.input)
    print(json.dumps({"records": len(records)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
