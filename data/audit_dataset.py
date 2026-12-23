"""Strict dataset quality-gate auditor (non-zero exit on any failure).

Usage:
    python -m data.audit_dataset --data-dir data/splits \
        --max-tokens 4096 --report-out data/audit_report.json

Gates:
1. 100% of train/val SFT assistant outputs re-verify via compute_reward.
2. Zero cross-split leakage (normalized query + document hashes).
3. Verdict distribution per split (missing classes / severe skew).
4. Citation position distribution ([S1] vs [S2] vs [S3+]) bias check.
5. Token lengths (tiktoken if installed, else chars//4; labeled in the
   report): p50/p95/p99/max, failing any example over --max-tokens.

Writes a JSON report (--report-out) and a Markdown summary beside it.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from data.build_splits import DEFAULT_VERDICT_RATIOS, SPLIT_NAMES
from data.corpora import (
    extract_task,
    query_hash,
    record_task_id,
    source_document_hash,
)
from eval.parser import extract_citations
from eval.verifier import compute_reward
from kurisu_research.schema import Verdict

SFT_SPLITS = ("train_sft", "val_sft")
_ALL_VERDICTS = tuple(verdict.value for verdict in Verdict)
_CITATION_BUCKETS = ("S1", "S2", "S3+")
_SKEW_TOLERANCE = 0.25
_MIN_SKEW_SAMPLE = 8
_MAX_CITATION_SHARE = 0.85
_MIN_CITATION_SAMPLE = 10


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    records: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _assistant_text(record: Mapping[str, object]) -> str | None:
    messages = record.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if isinstance(message, Mapping) and message.get("role") == "assistant":
                content = message.get("content")
                return str(content) if content is not None else ""
        return None
    for key in ("assistant", "raw_output", "text", "response"):
        if record.get(key):
            return str(record[key])
    return None


def _record_text(record: Mapping[str, object]) -> str:
    messages = record.get("messages")
    if isinstance(messages, list) and messages:
        return "\n".join(
            str(message.get("content", ""))
            for message in messages
            if isinstance(message, Mapping)
        )
    task = extract_task(record)
    if task is not None:
        parts = [task.query]
        parts.extend(source.text for source in task.sources)
        return "\n".join(parts)
    return json.dumps(record, ensure_ascii=False, sort_keys=True)


def _tokenizer():
    """Return (estimator_name, count_fn); tiktoken if available, else chars//4."""
    try:
        import tiktoken
    except ImportError:
        return "chars//4", lambda text: max(1, len(text) // 4)
    encoding = tiktoken.get_encoding("cl100k_base")
    return "tiktoken:cl100k_base", lambda text: len(encoding.encode(text))


def _percentile(sorted_values: list[int], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = rank - low
    return sorted_values[low] + fraction * (sorted_values[high] - sorted_values[low])


def _token_stats(values: list[int], max_tokens: int) -> dict[str, object]:
    ordered = sorted(values)
    return {
        "count": len(values),
        "p50": round(_percentile(ordered, 50), 2),
        "p95": round(_percentile(ordered, 95), 2),
        "p99": round(_percentile(ordered, 99), 2),
        "max": max(values) if values else 0,
        "over_limit": sum(1 for value in values if value > max_tokens),
    }


def _citation_bucket(citation: str) -> str:
    match = re.fullmatch(r"S(\d+)", citation)
    if not match:
        return "other"
    number = int(match.group(1))
    if number <= 1:
        return "S1"
    if number == 2:
        return "S2"
    return "S3+"


def audit_dataset(
    data_dir: str | Path,
    *,
    max_tokens: int = 4096,
    report_out: str | Path | None = None,
) -> tuple[dict[str, object], bool]:
    """Run all gates. Returns (report, passed) and writes report files."""
    data_dir = Path(data_dir)
    estimator_name, count_tokens = _tokenizer()
    splits: dict[str, list[dict[str, object]]] = {
        name: _read_jsonl(data_dir / f"{name}.jsonl") for name in SPLIT_NAMES
    }
    failures: list[str] = []
    split_summaries: dict[str, object] = {}
    query_hashes: dict[str, set[str]] = {}
    doc_hashes: dict[str, set[str]] = {}
    citation_counts: Counter[str] = Counter()
    token_values: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}

    # Gate 1: re-verify every SFT assistant output.
    sft_verified = 0
    sft_total = 0
    sft_failures: list[str] = []
    for name in SFT_SPLITS:
        for index, record in enumerate(splits[name]):
            sft_total += 1
            task_id = record_task_id(record, index)
            task = extract_task(record)
            assistant = _assistant_text(record)
            if task is None or assistant is None:
                sft_failures.append(f"{name}:{task_id}:unverifiable_record")
                continue
            report = compute_reward(assistant, task)
            if report.passed:
                sft_verified += 1
            else:
                sft_failures.append(f"{name}:{task_id}:{','.join(report.failures)}")
    sft_gate = sft_total == sft_verified
    if not sft_gate:
        failures.append("sft_reverification_failed")

    # Per-split collection for gates 2-5.
    for name in SPLIT_NAMES:
        verdict_counts: Counter[str] = Counter()
        split_query_hashes: set[str] = set()
        split_doc_hashes: set[str] = set()
        for record in splits[name]:
            task = extract_task(record)
            if task is not None:
                split_query_hashes.add(query_hash(task.query))
                split_doc_hashes.update(
                    source_document_hash(source) for source in task.sources
                )
                if task.expected_verdict is not None:
                    verdict_counts[task.expected_verdict.value] += 1
            else:
                assistant = _assistant_text(record)
                if assistant:
                    verdict_match = re.search(
                        r"## Verdict\s*\n\s*([A-Z_]+)", assistant
                    )
                    if verdict_match and verdict_match.group(1) in _ALL_VERDICTS:
                        verdict_counts[verdict_match.group(1)] += 1
            assistant = _assistant_text(record)
            if assistant:
                for citation in extract_citations(assistant):
                    citation_counts[_citation_bucket(citation)] += 1
            token_values[name].append(count_tokens(_record_text(record)))
        query_hashes[name] = split_query_hashes
        doc_hashes[name] = split_doc_hashes
        total = sum(verdict_counts.values())
        distribution = {
            verdict: round(verdict_counts[verdict] / total, 4) if total else 0.0
            for verdict in _ALL_VERDICTS
        }
        split_summaries[name] = {
            "records": len(splits[name]),
            "verdict_counts": {v: verdict_counts[v] for v in _ALL_VERDICTS},
            "verdict_distribution": distribution,
            "token_lengths": _token_stats(token_values[name], max_tokens),
        }

    # Gate 2: zero cross-split leakage (query and document hashes).
    leakage: list[str] = []
    for idx, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[idx + 1 :]:
            shared_queries = query_hashes[left] & query_hashes[right]
            shared_docs = doc_hashes[left] & doc_hashes[right]
            if shared_queries:
                leakage.append(f"query_leakage:{left}_vs_{right}:{len(shared_queries)}")
            if shared_docs:
                leakage.append(f"doc_leakage:{left}_vs_{right}:{len(shared_docs)}")
    leakage_gate = not leakage
    if leakage:
        failures.append("cross_split_leakage")

    # Gate 3: verdict distribution sanity per split.
    verdict_issues: list[str] = []
    for name in SPLIT_NAMES:
        summary = split_summaries[name]
        assert isinstance(summary, dict)
        total = summary["records"]
        if not isinstance(total, int) or total < _MIN_SKEW_SAMPLE:
            continue
        distribution = summary["verdict_distribution"]
        for verdict in _ALL_VERDICTS:
            share = distribution[verdict]
            if share == 0.0:
                verdict_issues.append(f"{name}:missing_verdict:{verdict}")
            elif abs(share - DEFAULT_VERDICT_RATIOS[verdict]) > _SKEW_TOLERANCE:
                verdict_issues.append(
                    f"{name}:verdict_skew:{verdict}={share:.2f}"
                    f"_target={DEFAULT_VERDICT_RATIOS[verdict]:.2f}"
                )
    verdict_gate = not verdict_issues
    if verdict_issues:
        failures.append("verdict_distribution_failed")

    # Gate 4: citation position bias.
    total_citations = sum(citation_counts[b] for b in _CITATION_BUCKETS)
    citation_distribution = {
        bucket: round(citation_counts[bucket] / total_citations, 4)
        if total_citations
        else 0.0
        for bucket in _CITATION_BUCKETS
    }
    if citation_counts["other"] and total_citations:
        citation_distribution["other"] = round(
            citation_counts["other"] / total_citations, 4
        )
    citation_issues: list[str] = []
    if total_citations >= _MIN_CITATION_SAMPLE:
        dominant = max(_CITATION_BUCKETS, key=lambda b: citation_distribution[b])
        if citation_distribution[dominant] > _MAX_CITATION_SHARE:
            citation_issues.append(
                f"citation_position_bias:{dominant}={citation_distribution[dominant]:.2f}"
            )
    citation_gate = not citation_issues
    if citation_issues:
        failures.append("citation_position_bias")

    # Gate 5: token lengths.
    token_issues: list[str] = []
    for name in SPLIT_NAMES:
        summary = split_summaries[name]
        assert isinstance(summary, dict)
        over = summary["token_lengths"]["over_limit"]
        if over:
            token_issues.append(f"{name}:over_token_limit:{over}")
    token_gate = not token_issues
    if token_issues:
        failures.append("over_token_limit")

    gates = {
        "sft_reverification": {
            "passed": sft_gate,
            "verified": sft_verified,
            "total": sft_total,
            "failures": sft_failures[:50],
        },
        "zero_leakage": {"passed": leakage_gate, "issues": leakage},
        "verdict_distribution": {"passed": verdict_gate, "issues": verdict_issues},
        "citation_positions": {
            "passed": citation_gate,
            "counts": {b: citation_counts[b] for b in _CITATION_BUCKETS},
            "distribution": citation_distribution,
            "issues": citation_issues,
        },
        "token_lengths": {
            "passed": token_gate,
            "estimator": estimator_name,
            "max_tokens": max_tokens,
            "issues": token_issues,
        },
    }
    passed = all(bool(gate["passed"]) for gate in gates.values())
    report: dict[str, object] = {
        "passed": passed,
        "data_dir": str(data_dir),
        "max_tokens": max_tokens,
        "token_estimator": estimator_name,
        "gates": gates,
        "splits": split_summaries,
        "failures": sorted(set(failures)),
    }
    if report_out is not None:
        _write_reports(report, Path(report_out))
    return report, passed


def _write_reports(report: Mapping[str, object], report_out: Path) -> Path:
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_path = report_out.with_suffix(".md")
    lines = [
        "# Dataset audit",
        "",
        f"- Passed: **{report['passed']}**",
        f"- Token estimator: `{report['token_estimator']}` (max {report['max_tokens']})",
        f"- Failures: {', '.join(report['failures']) or 'none'}",
        "",
        "## Gates",
        "",
    ]
    gates = report["gates"]
    assert isinstance(gates, Mapping)
    for name, gate in gates.items():
        status = "PASS" if gate["passed"] else "FAIL"  # type: ignore[index]
        lines.append(f"- {name}: {status}")
    lines += [
        "",
        "## Splits",
        "",
        "| Split | Records | p50 | p95 | p99 | max |",
        "|---|---|---|---|---|---|",
    ]
    splits = report["splits"]
    assert isinstance(splits, Mapping)
    for name, summary in splits.items():
        tokens = summary["token_lengths"]  # type: ignore[index]
        lines.append(
            f"| {name} | {summary['records']} | {tokens['p50']} | {tokens['p95']} "
            f"| {tokens['p99']} | {tokens['max']} |"
        )
    lines += ["", "## Verdict distribution", ""]
    for name, summary in splits.items():
        dist = summary["verdict_distribution"]  # type: ignore[index]
        rendered = ", ".join(f"{k}={v:.2f}" for k, v in dist.items())
        lines.append(f"- {name}: {rendered}")
    citation_gate = gates["citation_positions"]  # type: ignore[index]
    lines += [
        "",
        "## Citation positions",
        "",
        f"- distribution: {citation_gate['distribution']}",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="data.audit_dataset",
        description="Strict dataset quality-gate audit (non-zero exit on failure).",
    )
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--report-out", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report_out = (
        Path(args.report_out)
        if args.report_out
        else Path(args.data_dir) / "audit_report.json"
    )
    report, passed = audit_dataset(
        args.data_dir, max_tokens=args.max_tokens, report_out=report_out
    )
    print(f"audit {'PASS' if passed else 'FAIL'}: {report_out}")
    if report["failures"]:
        print("failures:", ", ".join(report["failures"]))  # type: ignore[arg-type]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
