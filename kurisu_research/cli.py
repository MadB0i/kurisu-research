"""Local research CLI with live deterministic citation verification.

    kurisu-research --query "What does the source say?" \
        --sources notes.txt paper.md
    kurisu-research --query "Q?" --source-text "Inline evidence." --json

Calls any OpenAI-compatible endpoint (stdlib urllib client, injectable
for tests), parses the response, and verifies it live with
eval.verifier.compute_reward — no ground-truth verdict is required.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from data.corpora import normalize_whitespace
from data.distill_sft import UrllibChatClient
from eval.parser import extract_citations, normalize_for_comparison, parse_output
from eval.run_benchmark import strip_think_blocks
from eval.verifier import compute_reward
from kurisu_research.prompts import build_messages
from kurisu_research.schema import ResearchTask, SourceDoc


def load_sources(
    paths: Sequence[str] | None = None,
    inline_texts: Sequence[str] | None = None,
) -> list[SourceDoc]:
    """Build numbered SourceDocs from files and/or inline snippets."""
    sources: list[SourceDoc] = []
    for path in paths or []:
        text = Path(path).read_text(encoding="utf-8")
        sources.append(
            SourceDoc(
                id=f"S{len(sources) + 1}",
                title=Path(path).name,
                text=normalize_whitespace(text),
            )
        )
    for snippet in inline_texts or []:
        sources.append(
            SourceDoc(id=f"S{len(sources) + 1}", text=normalize_whitespace(snippet))
        )
    return [source for source in sources if source.text]


def verify_live(
    raw_output: str,
    query: str,
    sources: Sequence[SourceDoc],
) -> dict[str, Any]:
    """Verify a raw response without a known ground-truth verdict."""
    task = ResearchTask(
        task_id="live-cli",
        query=query,
        sources=list(sources),
        expected_verdict=None,
    )
    report = compute_reward(raw_output, task)
    parsed = parse_output(raw_output)
    source_texts = {
        source.id: normalize_for_comparison(source.text) for source in sources
    }
    quote_verification: list[dict[str, Any]] = []
    for item in parsed.evidence:
        grounded = (
            item.source_id in source_texts
            and normalize_for_comparison(item.quote) in source_texts[item.source_id]
        )
        quote_verification.append(
            {
                "source_id": item.source_id,
                "quote": item.quote,
                "grounded": grounded,
                "status": "PASS" if grounded else "FAIL",
            }
        )
    valid_ids = {source.id for source in sources}
    fabricated: list[str] = []
    for citation in extract_citations(raw_output):
        if citation not in valid_ids and citation not in fabricated:
            fabricated.append(citation)
    return {
        "citation_validity": report.citation_validity,
        "quote_grounding": report.quote_grounding,
        "format_compliance": report.format_compliance,
        "claim_citation_coverage": report.claim_citation_coverage,
        "failures": report.failures,
        "fabricated_citations": fabricated,
        "quote_verification": quote_verification,
        "predicted_verdict": parsed.verdict.value if parsed.verdict else None,
        "passed": report.passed,
    }


def _call_client(client: Any, messages: Any, *, temperature: float, max_tokens: int) -> str:
    complete = getattr(client, "complete", None)
    if callable(complete):
        return str(complete(messages, temperature=temperature, max_tokens=max_tokens))
    return str(client(messages, temperature=temperature, max_tokens=max_tokens))


def run_query(
    query: str,
    sources: Sequence[SourceDoc],
    client: Any,
    *,
    temperature: float = 0.1,
    max_tokens: int = 1024,
    strip_think: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Call the model, optionally strip <think>, and verify live."""
    messages = build_messages(query, list(sources))
    raw = _call_client(client, messages, temperature=temperature, max_tokens=max_tokens)
    scored = strip_think_blocks(raw)[0] if strip_think else raw
    verification = verify_live(scored, query, list(sources))
    verification["raw_output"] = raw
    verification["think_stripped"] = strip_think and scored != raw
    return scored, verification


def _verification_footer(verification: Mapping[str, Any]) -> str:
    def badge(score: Any) -> str:
        return "PASS" if float(score) >= 1.0 else "FAIL"

    lines = [
        "--- Verification ---",
        f"Format: {badge(verification['format_compliance'])} "
        f"({float(verification['format_compliance']):.2f})",
        f"Citation validity: {badge(verification['citation_validity'])} "
        f"({float(verification['citation_validity']):.2f})",
        f"Quote grounding: {badge(verification['quote_grounding'])} "
        f"({float(verification['quote_grounding']):.2f})",
    ]
    fabricated = verification.get("fabricated_citations") or []
    if fabricated:
        lines.append(f"Fabricated citations: {', '.join(fabricated)}")
    for item in verification.get("quote_verification", []):
        lines.append(f"[{item['status']}] [{item['source_id']}] \"{item['quote']}\"")
    failures = verification.get("failures") or []
    if failures:
        lines.append("Failures: " + "; ".join(str(f) for f in failures))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kurisu-research",
        description="Evidence-grounded research CLI with live verification.",
    )
    parser.add_argument("--query", required=True)
    parser.add_argument(
        "--sources", nargs="*", default=None,
        help="One or more .txt/.md source files",
    )
    parser.add_argument(
        "--source-text", action="append", default=[],
        help="Inline source snippet (repeatable)",
    )
    parser.add_argument("--model", default="kurisu-4b-research")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--strip-think", action="store_true")
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--json", action="store_true", dest="json_output")
    return parser


def main(
    argv: Sequence[str] | None = None,
    client: Any = None,
) -> int:
    args = build_parser().parse_args(argv)
    sources = load_sources(args.sources, args.source_text)
    if not sources:
        print("error: provide --sources files and/or --source-text snippets", file=sys.stderr)
        return 2
    if client is None:
        api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
        client = UrllibChatClient(args.base_url, api_key=api_key, model=args.model)
    try:
        scored, verification = run_query(
            args.query,
            sources,
            client,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            strip_think=args.strip_think,
        )
    except Exception as exc:  # noqa: BLE001 - CLI surface: report, exit 1
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json_output:
        payload: dict[str, Any] = {
            "raw_output": scored,
            "parsed": parse_output(scored).model_dump(mode="json"),
            "citation_validity": verification["citation_validity"],
            "quote_grounding": verification["quote_grounding"],
            "failures": verification["failures"],
            "fabricated_citations": verification["fabricated_citations"],
            "quote_verification": verification["quote_verification"],
            "predicted_verdict": verification["predicted_verdict"],
        }
        print(json.dumps(payload, indent=2))
        return 0
    print(scored)
    if args.verify:
        print(_verification_footer(verification))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
