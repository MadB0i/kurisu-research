"""Corpus preparation orchestrator: balanced raw task pool builder.

Usage:
    python -m data.prepare_corpus --local-jsonl raw.jsonl \
        --output data/raw_tasks.jsonl --seed 42 --max-distractors 3

Combines local JSONL (and optionally HF datasets) with
data.trap_builder transforms to hit a configurable verdict mix:
native cases are preserved first, remaining quotas are synthesized
(unanswerable traps, partial-evidence compounds, numeric/polarity
conflicts) with seeded distractor injection and source shuffling.
All randomness flows from --seed, so runs are reproducible offline.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from data.build_splits import DEFAULT_VERDICT_RATIOS, parse_verdict_ratios
from data.corpora import SUPPORTED_HF_DATASETS, document_hash, load_jsonl_tasks
from data.trap_builder import (
    make_partial_evidence_case,
    make_synthetic_contradiction_case,
    make_unanswerable_trap,
    shuffle_and_pad_sources,
    synthesize_conflicting_source,
)
from kurisu_research.schema import ResearchTask, SourceDoc, Verdict

__all__ = [
    "build_balanced_pool",
    "main",
    "quota_counts",
    "synthesize_conflicting_source",
]


def quota_counts(total: int, ratios: Mapping[str, float]) -> dict[str, float]:
    """Largest-remainder quotas per verdict, summing exactly to total."""
    quotas: dict[str, float] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for verdict, ratio in ratios.items():
        exact = total * ratio
        base = int(exact)
        quotas[verdict] = base
        assigned += base
        remainders.append((exact - base, verdict))
    remainders.sort(key=lambda row: (-row[0], row[1]))
    for _, verdict in remainders[: total - assigned]:
        quotas[verdict] += 1
    return quotas


def _copy_with_id(task: ResearchTask, task_id: str) -> ResearchTask:
    copied = task.model_copy(deep=True)
    copied.task_id = task_id
    return copied


def _unique_id(base_id: str, round_no: int, used: set[str]) -> str:
    candidate = base_id if round_no == 0 else f"{base_id}-r{round_no}"
    counter = round_no
    while candidate in used:
        counter += 1
        candidate = f"{base_id}-r{counter}"
    used.add(candidate)
    return candidate


def build_balanced_pool(
    tasks: Sequence[ResearchTask],
    *,
    seed: int = 42,
    target_count: int | None = None,
    verdict_ratios: Mapping[str, float] | None = None,
    max_distractors: int = 3,
) -> list[ResearchTask]:
    """Build a verdict-balanced task pool deterministically from raw tasks."""
    ratios = dict(verdict_ratios or DEFAULT_VERDICT_RATIOS)
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError("verdict_ratios must sum to 1.0")
    if not tasks:
        raise ValueError("no input tasks to balance")
    total = target_count or len(tasks)
    if total < 1:
        raise ValueError("target_count must be >= 1")
    quotas = {
        verdict: int(quota)
        for verdict, quota in quota_counts(total, ratios).items()
    }

    rng = random.Random(seed)
    pool = sorted(tasks, key=lambda t: t.task_id)
    native: dict[str, list[ResearchTask]] = {v.value: [] for v in Verdict}
    answerable: list[ResearchTask] = []
    for task in pool:
        verdict = task.expected_verdict or Verdict.ANSWERED
        native[verdict.value].append(task)
        if verdict is Verdict.ANSWERED:
            answerable.append(task)
    rng.shuffle(answerable)
    # Dedupe the pool by content hash: multi-question sources (e.g.
    # one QASPER paper per question) repeat the same documents many
    # times, which would otherwise blow up distractor ranking.
    distractors: list[SourceDoc] = []
    seen_hashes: set[str] = set()
    for task in pool:
        for source in task.sources:
            source_hash = document_hash(source.text)
            if source_hash not in seen_hashes:
                seen_hashes.add(source_hash)
                distractors.append(source)
    used_ids: set[str] = set()
    results: list[ResearchTask] = []

    def add(task: ResearchTask, shuffle_seed: int) -> None:
        shuffled = shuffle_and_pad_sources(
            task, distractors, seed=shuffle_seed, max_distractors=max_distractors
        )
        round_no = 0
        base_id = shuffled.task_id
        while shuffled.task_id in used_ids:
            round_no += 1
            shuffled.task_id = f"{base_id}-r{round_no}"
        used_ids.add(shuffled.task_id)
        results.append(shuffled)

    def cycle(candidates: list[ResearchTask]):
        round_no = 0
        index = 0
        while candidates:
            yield round_no, candidates[index % len(candidates)]
            index += 1
            if index % len(candidates) == 0:
                round_no += 1
                rng.shuffle(candidates)

    # ANSWERED: native answered first, then re-shuffled/padded copies.
    needed = quotas["ANSWERED"] - len(native["ANSWERED"])
    for task in native["ANSWERED"][: quotas["ANSWERED"]]:
        add(task, seed + len(results))
    for round_no, task in cycle(answerable):
        if needed <= 0:
            break
        add(_copy_with_id(task, task.task_id), seed + 1000 * (round_no + 1) + len(results))
        needed -= 1

    # INSUFFICIENT_EVIDENCE: native traps first, then generated traps.
    for task in native["INSUFFICIENT_EVIDENCE"][: quotas["INSUFFICIENT_EVIDENCE"]]:
        add(task, seed + len(results))
    remaining = quotas["INSUFFICIENT_EVIDENCE"] - min(
        len(native["INSUFFICIENT_EVIDENCE"]), quotas["INSUFFICIENT_EVIDENCE"]
    )
    for round_no, task in cycle(list(answerable)):
        if remaining <= 0:
            break
        trap = make_unanswerable_trap(
            task, distractors, max_distractors=max(1, max_distractors - 1)
        )
        add(trap, seed + 2000 * (round_no + 1) + len(results))
        remaining -= 1

    # PARTIALLY_ANSWERED: native partials first, then compounds A+B.
    for task in native["PARTIALLY_ANSWERED"][: quotas["PARTIALLY_ANSWERED"]]:
        add(task, seed + len(results))
    remaining = quotas["PARTIALLY_ANSWERED"] - min(
        len(native["PARTIALLY_ANSWERED"]), quotas["PARTIALLY_ANSWERED"]
    )
    if remaining > 0 and len(answerable) < 2:
        raise ValueError("partial-evidence synthesis needs at least 2 answerable tasks")
    partner_cycle = cycle(list(answerable))
    for round_no, task_a in cycle(list(answerable)):
        if remaining <= 0:
            break
        _, task_b = next(partner_cycle)
        if task_b.task_id == task_a.task_id:
            task_b = next(task for task in answerable if task.task_id != task_a.task_id)
        add(
            make_partial_evidence_case(task_a, task_b),
            seed + 3000 * (round_no + 1) + len(results),
        )
        remaining -= 1

    # CONFLICTING_SOURCES: native pairs first, then synthetic conflicts.
    for task in native["CONFLICTING_SOURCES"][: quotas["CONFLICTING_SOURCES"]]:
        add(task, seed + len(results))
    remaining = quotas["CONFLICTING_SOURCES"] - min(
        len(native["CONFLICTING_SOURCES"]), quotas["CONFLICTING_SOURCES"]
    )
    conflict_attempts = 0
    max_conflict_attempts = max(100, len(answerable) * 10)
    for round_no, task in cycle(list(answerable)):
        if remaining <= 0 or conflict_attempts >= max_conflict_attempts:
            break
        conflict_attempts += 1
        try:
            synthetic = make_synthetic_contradiction_case(task, seed=seed + round_no)
        except ValueError:
            # No gold source in this task carries a flippable fact; skip it.
            continue
        add(synthetic, seed + 4000 * (round_no + 1) + len(results))
        remaining -= 1

    if not answerable and quotas["ANSWERED"] > len(native["ANSWERED"]):
        raise ValueError("no ANSWERED (or unlabeled) tasks to balance from")
    rng.shuffle(results)
    return results[:total]


def write_tasks_jsonl(tasks: Sequence[ResearchTask], path: str | Path) -> dict[str, int]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    by_verdict: Counter[str] = Counter()
    by_domain: Counter[str] = Counter()
    with path.open("w", encoding="utf-8") as handle:
        for task in tasks:
            handle.write(json.dumps(task.model_dump(mode="json")) + "\n")
            by_verdict[(task.expected_verdict or Verdict.ANSWERED).value] += 1
            by_domain[task.domain] += 1
    return {"total": len(tasks), "by_verdict": dict(by_verdict), "by_domain": dict(by_domain)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="data.prepare_corpus",
        description="Build a balanced raw task pool for distillation/splitting.",
    )
    parser.add_argument(
        "--local-jsonl", action="append", default=[], help="Local task JSONL (repeatable)"
    )
    parser.add_argument(
        "--hf-datasets",
        nargs="+",
        default=None,
        help=f"Optional HF datasets: {', '.join(SUPPORTED_HF_DATASETS)}",
    )
    parser.add_argument("--max-per-source", type=int, default=100)
    parser.add_argument("--output", "--out", dest="output", default="data/raw_tasks.jsonl")
    parser.add_argument("--target-count", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-distractors", type=int, default=3)
    parser.add_argument(
        "--verdict-ratios",
        default=None,
        help="e.g. ANSWERED:0.35,PARTIALLY_ANSWERED:0.2,"
        "CONFLICTING_SOURCES:0.25,INSUFFICIENT_EVIDENCE:0.2",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tasks: list[ResearchTask] = []
    for path in args.local_jsonl:
        tasks.extend(load_jsonl_tasks(path))
    hf_names: list[str] = []
    if args.hf_datasets:
        for item in args.hf_datasets:
            hf_names.extend(part.strip() for part in str(item).split(",") if part.strip())
    if hf_names:
        from data.corpora import load_hf_tasks

        for name in hf_names:
            tasks.extend(load_hf_tasks(name, limit=args.max_per_source))
    if not tasks:
        raise SystemExit("no input tasks: pass --local-jsonl and/or --hf-datasets")
    ratios = parse_verdict_ratios(args.verdict_ratios) if args.verdict_ratios else None
    balanced = build_balanced_pool(
        tasks,
        seed=args.seed,
        target_count=args.target_count,
        verdict_ratios=ratios,
        max_distractors=args.max_distractors,
    )
    breakdown = write_tasks_jsonl(balanced, args.output)
    print(json.dumps({"output": str(args.output), **breakdown}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
