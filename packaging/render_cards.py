"""Automated HF Dataset & Model Card renderers from real JSON artifacts.

    python -m packaging.render_cards --dataset-audit audit_report.json
    python -m packaging.render_cards \
        --benchmark-runs base=runs/base/summary.json sft=runs/sft/summary.json

Dataset card: YAML frontmatter + exact split counts, verdict
distribution, token percentiles, leakage gate result from the Phase 2
auditor report. Model card: YAML frontmatter, Ollama quickstart, GGUF
quant table, exact benchmark comparison (via eval.compare_runs), and
limitations. No metric is ever fabricated: with no benchmark runs the
model card shows an explicit `TBD (run benchmark)` placeholder.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

MODEL_REPO = "MadB0i/Kurisu-4B-Research"
GGUF_REPO = "MadB0i/Kurisu-4B-Research-GGUF"
DATASET_REPO = "MadB0i/kurisu-research-dataset"
BASE_MODEL = "Qwen/Qwen3.5-4B"
QUANTS = ("Q4_K_M", "Q5_K_M", "Q8_0")


def _pct(value: Any) -> str:
    return f"{float(value) * 100:.1f}%"


def render_dataset_card(audit: Mapping[str, Any] | None) -> str:
    lines = [
        "---",
        "license: apache-2.0",
        "tags:",
        "  - research",
        "  - citations",
        "  - rag",
        "  - grpo",
        "  - qwen",
        "  - gguf",
        "task_categories:",
        "  - text-generation",
        "language:",
        "  - en",
        "---",
        "",
        "# Kurisu Research Dataset",
        "",
        "Evidence-grounded research tasks (`ResearchTask`) with numbered "
        "sources, expected verdicts, dedicated traps, and zero-leakage "
        f"group splits. Dataset repo: `{DATASET_REPO}`.",
        "",
    ]
    if audit is None:
        lines += [
            "## Splits",
            "",
            "TBD (run the Phase 2 auditor with `--dataset-audit`).",
            "",
        ]
        return "\n".join(lines)
    splits = audit.get("splits") or {}
    total = sum(int(s.get("records", 0)) for s in splits.values() if isinstance(s, Mapping))
    lines += [
        f"Total rows: **{total}**",
        "",
        "## Splits",
        "",
        "| Split | Rows |",
        "|---|---|",
    ]
    for name in ("train_sft", "val_sft", "train_grpo", "benchmark_test"):
        entry = splits.get(name) or {}
        count = int(entry.get("records", 0)) if isinstance(entry, Mapping) else 0
        lines.append(f"| {name} | {count} |")
    lines += ["", "## Verdict distribution", "", "| Split | " + " | ".join(
        ["ANSWERED", "PARTIALLY_ANSWERED", "CONFLICTING_SOURCES", "INSUFFICIENT_EVIDENCE"]
    ) + " |", "|" + "---|" * 5]
    for name in ("train_sft", "val_sft", "train_grpo", "benchmark_test"):
        entry = splits.get(name) or {}
        dist = entry.get("verdict_distribution") or {} if isinstance(entry, Mapping) else {}
        cells = " | ".join(_pct(dist.get(v, 0.0)) for v in (
            "ANSWERED", "PARTIALLY_ANSWERED", "CONFLICTING_SOURCES", "INSUFFICIENT_EVIDENCE"
        ))
        lines.append(f"| {name} | {cells} |")
    lines += [
        "",
        "## Token lengths",
        "",
        f"Estimator: `{audit.get('token_estimator', 'chars//4')}` "
        f"(max_tokens={audit.get('max_tokens', 4096)})",
        "",
        "| Split | p50 | p95 | p99 | max |",
        "|---|---|---|---|---|",
    ]
    for name in ("train_sft", "val_sft", "train_grpo", "benchmark_test"):
        entry = splits.get(name) or {}
        tokens = entry.get("token_lengths") or {} if isinstance(entry, Mapping) else {}
        lines.append(
            f"| {name} | {tokens.get('p50', 0)} | {tokens.get('p95', 0)} "
            f"| {tokens.get('p99', 0)} | {tokens.get('max', 0)} |"
        )
    gates = audit.get("gates") or {}
    leakage = gates.get("zero_leakage") or {} if isinstance(gates, Mapping) else {}
    leakage_passed = leakage.get("passed") if isinstance(leakage, Mapping) else None
    lines += [
        "",
        "## Zero-leakage verification",
        "",
        f"- Cross-split leakage gate passed: **{leakage_passed}**",
        f"- Overall audit passed: **{audit.get('passed')}**",
        "- Splits were built with Union-Find over normalized query and "
        "source-document hashes, so a connected component lands in a "
        "single split.",
        "",
    ]
    return "\n".join(lines)


def render_model_card(
    runs: Mapping[str, str | Path] | None = None,
) -> str:
    lines = [
        "---",
        f"base_model: {BASE_MODEL}",
        "license: apache-2.0",
        "tags: [research, citations, rag, grpo, qwen, gguf]",
        "pipeline_tag: text-generation",
        "library_name: transformers",
        "---",
        "",
        "# Kurisu-4B-Research",
        "",
        "Open-weights evidence-grounded research model: strict five-section "
        "output, inline `[S#]` citations, verbatim quoted evidence, explicit "
        "contradictions and missing-evidence gaps. Trained in two stages "
        "(verifier-gated SFT, then GRPO/RLVR against the deterministic "
        "verifier) — no LLM-as-a-judge at any stage.",
        "",
        "## Quickstart (Ollama GGUF)",
        "",
        "```bash",
        f"ollama run hf.co/{GGUF_REPO}:Q4_K_M",
        "```",
        "",
        "Or from this repo:",
        "",
        "```bash",
        "ollama create kurisu-4b-research -f packaging/Modelfile",
        'kurisu-research --query "What do the sources say?" --sources notes.txt',
        "```",
        "",
        "## GGUF quantizations",
        "",
        "| Quant | File | Use |",
        "|---|---|---|",
    ]
    for quant in QUANTS:
        lines.append(f"| {quant} | Kurisu-4B-Research.{quant}.gguf | CPU/local |")
    lines += ["", "## Benchmarks", ""]
    if not runs:
        lines += [
            "TBD (run benchmark)",
            "",
            "Run `python -m eval.run_benchmark` on the gold/benchmark suite "
            "and re-render this card with `--benchmark-runs`. No metrics are "
            "shown until a real run exists.",
        ]
    else:
        from eval.compare_runs import compare_runs

        comparison = compare_runs(dict(runs), None)
        # Embed the exact comparison table (and paired-run diffs).
        lines.append(comparison.strip())
    lines += [
        "",
        "## Limitations",
        "",
        "- Answers are grounded only in the sources provided in the prompt; "
        "the model does not browse and cannot verify facts outside them.",
        "- Citation/quote verification is deterministic string checking "
        "against those provided sources, not external fact-checking.",
        "- Performance is benchmarked on the Kurisu gold/seed suites; "
        "results may differ on other domains, languages, or source formats.",
        "- Conflicting-source and insufficient-evidence behaviour depends "
        "on the provided sources actually containing (or lacking) evidence; "
        "near-miss distractors can still mislead the model.",
        "- This is a research-preview release; outputs should be verified "
        "before use in high-stakes decisions.",
        "",
    ]
    return "\n".join(lines)


def _load_json(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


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
        prog="packaging.render_cards",
        description="Render HF dataset/model cards from audit + benchmark JSON.",
    )
    parser.add_argument("--dataset-audit", default=None, help="audit_report.json")
    parser.add_argument(
        "--benchmark-runs", nargs="*", default=None,
        help="label=summary.json entries",
    )
    parser.add_argument("--out-dir", default="packaging")
    parser.add_argument("--dataset-out", default=None)
    parser.add_argument("--model-out", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.dataset_audit and not args.benchmark_runs:
        raise SystemExit("pass --dataset-audit and/or --benchmark-runs")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset_audit:
        audit = _load_json(args.dataset_audit)
        dataset_path = Path(args.dataset_out) if args.dataset_out else out_dir / "DATASET_CARD.md"
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        dataset_path.write_text(render_dataset_card(audit), encoding="utf-8")
        print(f"wrote {dataset_path}")
    if args.benchmark_runs:
        runs = parse_runs_arg(args.benchmark_runs)
        model_path = Path(args.model_out) if args.model_out else out_dir / "MODEL_CARD.md"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_text(render_model_card(runs), encoding="utf-8")
        print(f"wrote {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
