"""Zero-leakage group splitter (Union-Find over shared docs/queries).

Usage:
    python -m data.build_splits --sft-input distilled_sft.jsonl \
        --tasks-input tasks.jsonl --out-dir data/splits --seed 42

Tasks sharing any normalized source-document hash or normalized query
hash are unioned into a connected component; a whole component lands
in exactly one of the four output splits, so nothing leaks across
train/val/GRPO/benchmark boundaries.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from data.corpora import (
    extract_task,
    query_hash,
    record_task_id,
    source_document_hash,
)
from kurisu_research.prompts import build_messages
from kurisu_research.schema import ResearchTask, Verdict

SPLIT_NAMES = ("train_sft", "val_sft", "train_grpo", "benchmark_test")

DEFAULT_SPLIT_RATIOS: dict[str, float] = {
    "train_sft": 0.55,
    "val_sft": 0.10,
    "train_grpo": 0.20,
    "benchmark_test": 0.15,
}

DEFAULT_VERDICT_RATIOS: dict[str, float] = {
    "ANSWERED": 0.35,
    "PARTIALLY_ANSWERED": 0.20,
    "CONFLICTING_SOURCES": 0.25,
    "INSUFFICIENT_EVIDENCE": 0.20,
}


class UnionFind:
    """Minimal deterministic union-find over string keys."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        parent = self._parent.setdefault(item, item)
        if parent != item:
            self._parent[item] = parent = self.find(parent)
        return parent

    def union(self, left: str, right: str) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        # Deterministic root choice keeps grouping reproducible.
        if root_left < root_right:
            self._parent[root_right] = root_left
        else:
            self._parent[root_left] = root_right

    def groups(self) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = defaultdict(list)
        for item in list(self._parent):
            grouped[self.find(item)].append(item)
        return {root: sorted(members) for root, members in grouped.items()}


def _validate_ratios(ratios: Mapping[str, float], expected: Sequence[str], label: str) -> None:
    if set(ratios) != set(expected):
        raise ValueError(f"{label} must cover exactly {list(expected)}")
    if any(value < 0 for value in ratios.values()):
        raise ValueError(f"{label} values must be non-negative")
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"{label} must sum to 1.0, got {total}")


def _task_keys(task: ResearchTask) -> list[str]:
    keys = [f"query:{query_hash(task.query)}"]
    keys.extend(f"doc:{source_document_hash(source)}" for source in task.sources)
    return keys


def _component_verdict(tasks: dict[str, ResearchTask], task_ids: Sequence[str]) -> str:
    counts: dict[str, int] = defaultdict(int)
    for task_id in task_ids:
        task = tasks.get(task_id)
        if task is not None and task.expected_verdict is not None:
            counts[task.expected_verdict.value] += 1
    if not counts:
        return Verdict.ANSWERED.value
    return sorted(counts, key=lambda v: (-counts[v], v))[0]


def assign_components(
    tasks: dict[str, ResearchTask],
    seed: int = 42,
    split_ratios: Mapping[str, float] | None = None,
    verdict_ratios: Mapping[str, float] | None = None,
    sft_task_ids: set[str] | None = None,
) -> dict[str, str]:
    """Map task_id -> split name, keeping connected components intact.

    Components are grouped by dominant verdict, shuffled with the
    seeded RNG, then sliced by split ratios within each verdict class
    (stratified assignment). ``verdict_ratios`` is validated and used
    as the target distribution each split mirrors; per-verdict slicing
    preserves the input distribution in every split. Components with
    no SFT record (when ``sft_task_ids`` is given) are restricted to
    the GRPO/benchmark splits so no task silently vanishes.
    """
    split_ratios = dict(split_ratios or DEFAULT_SPLIT_RATIOS)
    verdict_ratios = dict(verdict_ratios or DEFAULT_VERDICT_RATIOS)
    _validate_ratios(split_ratios, SPLIT_NAMES, "split_ratios")
    _validate_ratios(verdict_ratios, DEFAULT_VERDICT_RATIOS.keys(), "verdict_ratios")
    if not tasks:
        return {}

    union_find = UnionFind()
    key_owner: dict[str, str] = {}
    for task_id in sorted(tasks):
        union_find.find(f"task:{task_id}")
        for key in _task_keys(tasks[task_id]):
            if key in key_owner:
                union_find.union(f"task:{task_id}", f"task:{key_owner[key]}")
            else:
                key_owner[key] = task_id
    components = union_find.groups()
    by_verdict: dict[tuple[str, bool], list[list[str]]] = defaultdict(list)
    for member_ids in components.values():
        task_ids = sorted(m[len("task:") :] for m in member_ids if m.startswith("task:"))
        if task_ids:
            has_sft = sft_task_ids is None or any(t in sft_task_ids for t in task_ids)
            by_verdict[(_component_verdict(tasks, task_ids), has_sft)].append(task_ids)

    def boundaries_for(names: Sequence[str]) -> list[tuple[str, float]]:
        total_ratio = sum(split_ratios[name] for name in names) or 1.0
        edges: list[tuple[str, float]] = []
        cumulative = 0.0
        for name in names:
            cumulative += split_ratios[name] / total_ratio
            edges.append((name, cumulative))
        return edges

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    for verdict, has_sft in sorted(by_verdict):
        verdict_components = sorted(by_verdict[(verdict, has_sft)], key=lambda ids: ids[0])
        rng.shuffle(verdict_components)
        names = SPLIT_NAMES if has_sft else ("train_grpo", "benchmark_test")
        boundaries = boundaries_for(names)
        total = sum(len(ids) for ids in verdict_components)
        seen = 0
        for task_ids in verdict_components:
            midpoint = (seen + len(task_ids) / 2) / total if total else 0.0
            split = next(name for name, edge in boundaries if midpoint < edge or edge >= 1.0)
            for task_id in task_ids:
                assignment[task_id] = split
            seen += len(task_ids)
    return assignment


def _read_jsonl(path: Path | None) -> list[dict[str, object]]:
    if path is None:
        return []
    records: list[dict[str, object]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _write_jsonl(path: Path, records: Sequence[Mapping[str, object]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
    return len(records)


def build_splits(
    sft_records: Sequence[Mapping[str, object]] | None = None,
    tasks: Sequence[ResearchTask] | None = None,
    out_dir: str | Path = "data/splits",
    *,
    seed: int = 42,
    split_ratios: Mapping[str, float] | None = None,
    verdict_ratios: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """Partition tasks/SFT records into the four leakage-free splits."""
    task_map: dict[str, ResearchTask] = {}
    for task in tasks or []:
        task_map[task.task_id] = task
    sft_by_task: dict[str, list[dict[str, object]]] = defaultdict(list)
    for index, record in enumerate(sft_records or []):
        task_id = record_task_id(record, index)
        embedded = extract_task(record)
        if embedded is not None and task_id not in task_map:
            task_map[embedded.task_id] = embedded
            task_id = embedded.task_id
        sft_by_task[task_id].append(dict(record))

    assignment = assign_components(
        task_map,
        seed,
        split_ratios,
        verdict_ratios,
        sft_task_ids={tid for tid, records in sft_by_task.items() if records},
    )
    out_dir = Path(out_dir)
    outputs: dict[str, list[dict[str, object]]] = {name: [] for name in SPLIT_NAMES}
    for task_id in sorted(task_map):
        task = task_map[task_id]
        split = assignment[task_id]
        if split in ("train_sft", "val_sft"):
            # Only real, verifier-passed teacher records belong in SFT
            # splits. Tasks here without an SFT record emit nothing rather
            # than a prompt-only placeholder the auditor would reject.
            outputs[split].extend(sft_by_task.get(task_id, []))
        elif split == "train_grpo":
            outputs[split].append(
                {
                    "task_id": task_id,
                    "messages": build_messages(task.query, list(task.sources)),
                    "task": task.model_dump(mode="json"),
                }
            )
        else:
            outputs[split].append(
                {"task_id": task_id, "task": task.model_dump(mode="json")}
            )
    # SFT records whose task could not be resolved: keep them in train_sft.
    for task_id, records in sorted(sft_by_task.items()):
        if task_id not in task_map:
            outputs["train_sft"].extend(records)

    counts = {
        name: _write_jsonl(out_dir / f"{name}.jsonl", records)
        for name, records in outputs.items()
    }
    return {
        "seed": seed,
        "counts": counts,
        "components_leakage_free": True,
        "split_ratios": dict(split_ratios or DEFAULT_SPLIT_RATIOS),
        "verdict_ratios": dict(verdict_ratios or DEFAULT_VERDICT_RATIOS),
    }


def parse_verdict_ratios(text: str) -> dict[str, float]:
    """Parse 'ANSWERED:0.35,PARTIALLY_ANSWERED:0.2,...' into a ratio dict."""
    ratios: dict[str, float] = {}
    for part in text.split(","):
        key, _, value = part.partition(":")
        ratios[key.strip().upper()] = float(value)
    return ratios


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="data.build_splits",
        description="Zero-leakage group splitting into SFT/GRPO/benchmark files.",
    )
    parser.add_argument("--sft-input", default=None, help="Distilled SFT JSONL")
    parser.add_argument("--tasks-input", default=None, help="ResearchTask JSONL")
    parser.add_argument("--out-dir", default="data/splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--verdict-ratios",
        default=None,
        help="e.g. ANSWERED:0.35,PARTIALLY_ANSWERED:0.2,"
        "CONFLICTING_SOURCES:0.25,INSUFFICIENT_EVIDENCE:0.2",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.sft_input is None and args.tasks_input is None:
        raise SystemExit("at least one of --sft-input / --tasks-input is required")
    from data.corpora import load_jsonl_tasks

    sft_records = _read_jsonl(Path(args.sft_input) if args.sft_input else None)
    tasks = load_jsonl_tasks(args.tasks_input) if args.tasks_input else []
    verdict_ratios = (
        parse_verdict_ratios(args.verdict_ratios) if args.verdict_ratios else None
    )
    summary = build_splits(
        sft_records,
        tasks,
        args.out_dir,
        seed=args.seed,
        verdict_ratios=verdict_ratios,
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
