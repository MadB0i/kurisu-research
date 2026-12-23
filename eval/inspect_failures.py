"""Failure audit helper: manually verify every benchmark failure.

Usage:
    python -m eval.inspect_failures --predictions runs/base/predictions.jsonl \
        --tasks eval/gold_cases.jsonl [--rescore] [--out audit.md]

Without --rescore, saved prediction fields (passed/failures) are used.
With --rescore, each saved raw output is re-scored with the current
eval.verifier.compute_reward, so updated baseline numbers appear
without re-running GPU inference. Output is grouped by
(expected_verdict -> predicted_verdict) with domain, failure reasons,
and Synthesis / Missing Evidence snippets per failing task.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from data.corpora import normalize_whitespace
from eval.parser import parse_output
from eval.run_benchmark import strip_think_blocks
from eval.verifier import compute_reward, load_tasks
from kurisu_research.schema import ResearchTask, Verdict

_VERDICT_ORDER = {verdict.value: idx for idx, verdict in enumerate(Verdict)}


def _snippet(text: str, limit: int = 240) -> str:
    compact = normalize_whitespace(text)
    if len(compact) <= limit:
        return compact or "(none)"
    return compact[:limit].rstrip() + "…"


def _raw_text(record: Mapping[str, object]) -> str:
    for key in ("raw_output", "output", "text"):
        value = record.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _predicted_label(record: Mapping[str, object], text: str, rescore: bool) -> str:
    if not rescore:
        predicted = record.get("predicted_verdict")
        if isinstance(predicted, str) and predicted:
            return predicted
    verdict = parse_output(text).verdict
    return verdict.value if verdict is not None else "INVALID"


def build_failure_audit(
    predictions: Sequence[Mapping[str, object]],
    tasks: Sequence[ResearchTask],
    *,
    rescore: bool = False,
    include_passing: bool = False,
) -> str:
    """Render the grouped failure-audit Markdown."""
    task_map = {task.task_id: task for task in tasks}
    groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    total = 0
    failing_total = 0
    for record in predictions:
        task_id = str(record.get("task_id") or "unknown")
        task = task_map.get(task_id)
        text = _raw_text(record)
        if rescore:
            metadata = record.get("metadata")
            if isinstance(metadata, Mapping) and metadata.get("strip_think"):
                text = strip_think_blocks(text)[0]
            if task is not None:
                report = compute_reward(text, task)
                passed = report.passed
                failures = list(report.failures)
            else:
                passed = bool(record.get("passed") is True)
                failures = [str(f) for f in record.get("failures", [])]  # type: ignore[union-attr]
                failures = failures or ["missing_task_in_tasks_file"]
        else:
            passed = record.get("passed") is True
            raw_failures = record.get("failures")
            failures = (
                [str(f) for f in raw_failures] if isinstance(raw_failures, list) else []
            )
            if not passed and not failures:
                failures = ["failed (no failure reasons recorded)"]
        total += 1
        if passed and not include_passing:
            continue
        failing_total += 0 if passed else 1
        parsed = parse_output(text)
        expected = (
            task.expected_verdict.value
            if task is not None and task.expected_verdict is not None
            else str(record.get("expected_verdict") or "UNKNOWN")
        )
        predicted = _predicted_label(record, text, rescore)
        groups[(expected, predicted)].append(
            {
                "task_id": task_id,
                "domain": task.domain if task is not None else "unknown",
                "passed": passed,
                "failures": failures,
                "synthesis": parsed.synthesis,
                "missing_evidence": (
                    parsed.missing_evidence_raw
                    if parsed.missing_evidence_raw
                    else "None."
                ),
                "contradictions": parsed.contradictions_raw or "(none)",
            }
        )

    lines = [
        "# Failure audit",
        "",
        f"- Mode: {'rescore (current verifier)' if rescore else 'saved predictions'}",
        f"- Total predictions: {total}",
        f"- Failures listed: {failing_total}",
        "",
    ]
    if not groups:
        lines.append("No failures to audit.")
        return "\n".join(lines) + "\n"
    ordered = sorted(
        groups,
        key=lambda key: (
            _VERDICT_ORDER.get(key[0], 99),
            key[0],
            _VERDICT_ORDER.get(key[1], 99),
            key[1],
        ),
    )
    for expected, predicted in ordered:
        items = sorted(groups[(expected, predicted)], key=lambda i: str(i["task_id"]))
        lines.append(f"## {expected} -> {predicted} (N={len(items)})")
        lines.append("")
        for item in items:
            status = "PASS" if item["passed"] else "FAIL"
            lines.append(f"### {item['task_id']} ({item['domain']}) [{status}]")
            lines.append(
                "- Failures: "
                + ("; ".join(str(f) for f in item["failures"]) or "none")
            )
            lines.append(f"- Synthesis: {_snippet(str(item['synthesis']))}")
            lines.append(
                f"- Missing Evidence: {_snippet(str(item['missing_evidence']))}"
            )
            lines.append(
                f"- Contradictions: {_snippet(str(item['contradictions']))}"
            )
            lines.append("")
    return "\n".join(lines)


def _load_predictions(path: str | Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval.inspect_failures",
        description="Audit benchmark failures grouped by expected -> predicted.",
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--rescore", action="store_true")
    parser.add_argument("--out", default=None)
    parser.add_argument("--all", action="store_true", dest="include_passing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        predictions = _load_predictions(args.predictions)
        tasks = load_tasks(args.tasks)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}")
        return 2
    report = build_failure_audit(
        predictions, tasks, rescore=args.rescore, include_passing=args.include_passing
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"wrote {out_path}")
    else:
        print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
