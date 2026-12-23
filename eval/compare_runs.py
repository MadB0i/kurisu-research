"""Side-by-side benchmark comparator (Markdown, regression diffs).

Usage:
    python -m eval.compare_runs \
        --runs base=runs/base/summary.json sft=runs/sft/summary.json \
        --out comparison.md

When predictions.jsonl sits next to each summary.json, consecutive
runs are diffed task-by-task: IMPROVED (FAIL -> PASS) and
REGRESSED (PASS -> FAIL) task IDs with their failure reasons.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from eval.run_benchmark import SUBSCORES

_METRIC_ROWS: tuple[tuple[str, str], ...] = (
    ("Strict Pass Rate", "strict_pass_rate"),
    ("Overall Reward", "overall_reward"),
)

# Conditional metrics are never diluted across non-applicable tasks;
# each row shows its exact denominator (uniform N) or a denominator row.
_CONDITIONAL_ROWS: tuple[tuple[str, str, str, str], ...] = (
    (
        "Contradiction Recall",
        "contradiction_recall_on_conflicts",
        "conflict_task_count",
        "conflicts",
    ),
    (
        "Contradiction False-Positive Rate",
        "contradiction_false_positive_rate",
        "non_conflict_task_count",
        "non-conflicts",
    ),
    (
        "Quote Grounding",
        "quote_grounding_on_quoted",
        "quoted_task_count",
        "quoted",
    ),
)


def _load_summary(path: Path) -> dict[str, object]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"summary is not a JSON object: {path}")
    # Tolerate summaries written by other tools using alias key names.
    data.setdefault("overall_reward", data.get("mean_reward", 0.0))
    data.setdefault("strict_pass_rate", data.get("pass_rate", 0.0))
    return data


def _load_predictions(summary_path: Path) -> dict[str, dict[str, object]] | None:
    predictions = summary_path.parent / "predictions.jsonl"
    if not predictions.exists():
        return None
    records: dict[str, dict[str, object]] = {}
    for line in predictions.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if isinstance(record, dict) and record.get("task_id"):
                records[str(record["task_id"])] = record
    return records


def _metric(summary: Mapping[str, object], key: str) -> float:
    subscores = summary.get("subscore_means")
    if isinstance(subscores, Mapping) and key in subscores:
        return float(subscores[key])  # type: ignore[arg-type]
    value = summary.get(key, 0.0)
    return float(value) if isinstance(value, int | float) else 0.0


def _failures(record: Mapping[str, object]) -> list[str]:
    raw = record.get("failures")
    if isinstance(raw, list):
        return [str(item) for item in raw]
    report = record.get("verification_report")
    if isinstance(report, Mapping) and isinstance(report.get("failures"), list):
        return [str(item) for item in report["failures"]]
    return []


def compare_runs(
    runs: Mapping[str, str | Path],
    out_path: str | Path | None = None,
) -> str:
    """Build the comparison Markdown for ordered label -> summary paths."""
    labels = list(runs)
    summaries = {label: _load_summary(Path(runs[label])) for label in labels}
    lines = ["# Benchmark comparison", ""]
    header = "| Metric | " + " | ".join(labels) + " |"
    divider = "|" + "---|" * (len(labels) + 1)
    lines += [header, divider]
    for label_text, key in _METRIC_ROWS:
        cells = " | ".join(f"{_metric(summaries[label], key):.6f}" for label in labels)
        lines.append(f"| {label_text} | {cells} |")
    for subscore in SUBSCORES:
        cells = " | ".join(f"{_metric(summaries[label], subscore):.6f}" for label in labels)
        lines.append(f"| {subscore} | {cells} |")
    for label_text, key in (
        ("Trap Hallucination Rate", "trap_hallucination_rate"),
        ("False Abstention Rate", "false_abstention_rate"),
        ("Fabricated Citation Rate", "fabricated_citation_rate"),
        ("Unverified Quote Rate", "unverified_quote_rate"),
    ):
        cells = " | ".join(f"{_metric(summaries[label], key):.6f}" for label in labels)
        lines.append(f"| {label_text} | {cells} |")
    for label_text, key, count_key, denominator_word in _CONDITIONAL_ROWS:
        cells = " | ".join(f"{_metric(summaries[label], key):.6f}" for label in labels)
        counts = [
            int(summaries[label].get(count_key, 0) or 0) for label in labels
        ]
        if len(set(counts)) == 1:
            row_label = f"{label_text} ({denominator_word}, N={counts[0]})"
            lines.append(f"| {row_label} | {cells} |")
        else:
            lines.append(f"| {label_text} ({denominator_word}) | {cells} |")
            count_cells = " | ".join(str(c) for c in counts)
            lines.append(f"| {label_text} Denominator ({denominator_word}) | {count_cells} |")

    predictions = {
        label: _load_predictions(Path(runs[label])) for label in labels
    }
    for left, right in zip(labels, labels[1:], strict=False):
        previous, current = predictions[left], predictions[right]
        lines += ["", f"## {left} -> {right}"]
        if previous is None or current is None:
            lines.append("")
            lines.append("Paired predictions.jsonl not available; no diff computed.")
            continue
        common = sorted(set(previous) & set(current))
        improved = [
            tid
            for tid in common
            if previous[tid].get("passed") is not True
            and current[tid].get("passed") is True
        ]
        regressed = [
            tid
            for tid in common
            if previous[tid].get("passed") is True
            and current[tid].get("passed") is not True
        ]
        lines.append("")
        lines.append(f"IMPROVED (FAIL -> PASS): {len(improved)}")
        for tid in improved:
            reasons = "; ".join(_failures(previous[tid])) or "no failures recorded"
            lines.append(f"- {tid} (was failing: {reasons})")
        lines.append(f"REGRESSED (PASS -> FAIL): {len(regressed)}")
        for tid in regressed:
            reasons = "; ".join(_failures(current[tid])) or "no failures recorded"
            lines.append(f"- {tid} (failures: {reasons})")
    markdown = "\n".join(lines) + "\n"
    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown, encoding="utf-8")
    return markdown


def parse_runs_arg(values: Sequence[str]) -> dict[str, Path]:
    runs: dict[str, Path] = {}
    for value in values:
        label, sep, path = value.partition("=")
        if not sep or not label.strip() or not path.strip():
            raise ValueError(f"expected label=path, got {value!r}")
        runs[label.strip()] = Path(path.strip())
    return runs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval.compare_runs",
        description="Compare benchmark summaries and paired predictions.",
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="label=path/to/summary.json entries",
    )
    parser.add_argument("--out", default="comparison.md")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    compare_runs(parse_runs_arg(args.runs), args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
