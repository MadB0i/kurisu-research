"""Kurisu HF Space demo (Gradio, lazily imported).

Pure logic (evaluate_live_response, demo presets, source parsing) is
importable and CPU-testable without gradio installed. `build_demo()`
imports gradio only when actually launching the UI.

Backend: any OpenAI-compatible endpoint via env vars
KURISU_BASE_URL (default http://localhost:11434/v1),
KURISU_MODEL (default kurisu-4b-research), KURISU_API_KEY.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.corpora import normalize_whitespace
from eval.parser import extract_citations, normalize_for_comparison, parse_output
from eval.verifier import compute_reward
from kurisu_research.prompts import build_messages
from kurisu_research.schema import ResearchTask, SourceDoc

DEMO_EXAMPLES: list[dict[str, Any]] = [
    {
        "name": "Contradiction (conflicting sources)",
        "query": "What cure rate did the trial report?",
        "sources": [
            {"id": "S1", "text": "The trial reported a cure rate of 82 percent for the treatment."},
            {"id": "S2", "text": "The trial reported a cure rate of 64 percent for the treatment."},
        ],
        "expected_verdict": "CONFLICTING_SOURCES",
    },
    {
        "name": "Unanswerable trap (insufficient evidence)",
        "query": "What is the exact melting point of the heat-shield alloy?",
        "sources": [
            {
                "id": "S1",
                "text": (
                    "The heat shield used an ablative material that "
                    "protected the capsule during re-entry."
                ),
            },
            {"id": "S2", "text": "The lunar lander descended using a throttleable descent engine."},
        ],
        "expected_verdict": "INSUFFICIENT_EVIDENCE",
    },
    {
        "name": "Multi-source synthesis",
        "query": "When were versions 2.1 and 2.2 released, and what did each add?",
        "sources": [
            {
                "id": "S1",
                "text": "Version 2.1 was released on 3 March 2024 and added citation search.",
            },
            {
                "id": "S2",
                "text": (
                    "Version 2.2 was released on 18 June 2024 and added "
                    "contradiction detection."
                ),
            },
            {
                "id": "S3",
                "text": "Version 2.0 was released in January 2024 with a refreshed interface.",
            },
        ],
        "expected_verdict": "ANSWERED",
    },
]


def _coerce_sources(sources: Sequence[Any]) -> list[SourceDoc]:
    coerced: list[SourceDoc] = []
    for index, source in enumerate(sources, start=1):
        if isinstance(source, SourceDoc):
            coerced.append(source)
        elif isinstance(source, Mapping):
            coerced.append(
                SourceDoc(
                    id=str(source.get("id") or f"S{index}"),
                    title=str(source["title"]) if source.get("title") else None,
                    text=normalize_whitespace(str(source.get("text", ""))),
                )
            )
        else:
            coerced.append(
                SourceDoc(id=f"S{index}", text=normalize_whitespace(str(source)))
            )
    return [s for s in coerced if s.text]


_SOURCE_HEADER_RE = re.compile(r"^\[(S\d+)\]\s*(.*)$")


def parse_sources_text(text: str) -> list[SourceDoc]:
    """Parse UI source text: `[S1] optional title` headers, blank-line split."""
    blocks: list[tuple[str, str]] = []
    current_id: str | None = None
    current_lines: list[str] = []
    for line in text.splitlines():
        match = _SOURCE_HEADER_RE.match(line.strip())
        if match:
            if current_id is not None:
                blocks.append((current_id, " ".join(current_lines)))
            current_id = match.group(1)
            current_lines = [match.group(2)] if match.group(2) else []
        elif current_id is not None:
            current_lines.append(line.strip())
    if current_id is not None:
        blocks.append((current_id, " ".join(current_lines)))
    if not blocks:
        parts = [normalize_whitespace(p) for p in re.split(r"\n\s*\n", text) if p.strip()]
        return [SourceDoc(id=f"S{i}", text=p) for i, p in enumerate(parts, 1)]
    return [
        SourceDoc(id=source_id, text=normalize_whitespace(body))
        for source_id, body in blocks
        if normalize_whitespace(body)
    ]


def format_sources_text(sources: Sequence[Mapping[str, Any]]) -> str:
    return "\n\n".join(f"[{s['id']}] {s['text']}" for s in sources)


def get_demo_example(name: str) -> dict[str, Any] | None:
    for example in DEMO_EXAMPLES:
        if example["name"] == name:
            return example
    return None


def evaluate_live_response(
    raw_output: str,
    query: str,
    sources: Sequence[Any],
) -> dict[str, Any]:
    """Deterministic live verification panel data (no gradio, no LLM judge)."""
    coerced = _coerce_sources(sources)
    task = ResearchTask(
        task_id="gradio-demo", query=query, sources=coerced, expected_verdict=None
    )
    report = compute_reward(raw_output, task)
    parsed = parse_output(raw_output)
    source_texts = {s.id: normalize_for_comparison(s.text) for s in coerced}
    quote_results = []
    for item in parsed.evidence:
        grounded = (
            item.source_id in source_texts
            and normalize_for_comparison(item.quote) in source_texts[item.source_id]
        )
        quote_results.append(
            {
                "source_id": item.source_id,
                "quote": item.quote,
                "grounded": grounded,
                "status": "PASS" if grounded else "FAIL",
            }
        )
    valid_ids = {s.id for s in coerced}
    fabricated = [
        c for c in dict.fromkeys(extract_citations(raw_output)) if c not in valid_ids
    ]

    def badge(score: float) -> dict[str, Any]:
        return {"status": "PASS" if score >= 1.0 else "FAIL", "score": score}

    return {
        "output": raw_output,
        "parsed_verdict": parsed.verdict.value if parsed.verdict else "INVALID",
        "format": badge(report.format_compliance),
        "citation_validity": badge(report.citation_validity),
        "quote_grounding": badge(report.quote_grounding),
        "claim_citation_coverage": badge(report.claim_citation_coverage),
        "quote_verification": quote_results,
        "fabricated_citations": fabricated,
        "failures": report.failures,
        "passed": report.passed,
        "overall_score": report.overall_score,
    }


def run_model(
    query: str,
    sources: Sequence[Any],
    client: Any = None,
    *,
    model: str | None = None,
    base_url: str | None = None,
) -> str:
    """Call the configured OpenAI-compatible backend and return raw text."""
    if client is None:
        from data.distill_sft import UrllibChatClient

        api_key = os.environ.get("KURISU_API_KEY", "")
        client = UrllibChatClient(
            base_url or os.environ.get("KURISU_BASE_URL", "http://localhost:11434/v1"),
            api_key=api_key,
            model=model or os.environ.get("KURISU_MODEL", "kurisu-4b-research"),
        )
    coerced = _coerce_sources(sources)
    messages = build_messages(query, coerced)
    complete = getattr(client, "complete", None)
    if callable(complete):
        return str(complete(messages, temperature=0.1, max_tokens=1024))
    return str(client(messages, temperature=0.1, max_tokens=1024))


def _panel_markdown(result: Mapping[str, Any]) -> str:
    def badge_text(key: str) -> str:
        entry = result[key]
        if isinstance(entry, Mapping):
            return f"{entry.get('status', 'FAIL')} ({float(entry.get('score', 0)):.2f})"
        return str(entry)

    lines = [
        "### Verification Panel (deterministic, zero LLM-as-a-judge)",
        "",
        f"- **Format:** {badge_text('format')}",
        f"- **Citation Validity:** {badge_text('citation_validity')}",
        f"- **Verbatim Quote Grounding:** {badge_text('quote_grounding')}",
        f"- **Predicted verdict:** {result.get('parsed_verdict')}",
    ]
    fabricated = result.get("fabricated_citations") or []
    if fabricated:
        lines.append(f"- **Fabricated citations:** {', '.join(fabricated)}")
    for item in result.get("quote_verification", []):
        if isinstance(item, Mapping):
            lines.append(
                f"- [{item.get('status')}] [{item.get('source_id')}] "
                f"\"{item.get('quote')}\""
            )
    failures = result.get("failures") or []
    if failures:
        lines.append(f"- **Failures:** {'; '.join(str(f) for f in failures)}")
    return "\n".join(lines)


def build_demo(client: Any = None):
    """Build the Gradio UI. Imports gradio lazily (only used in Spaces)."""
    import gradio as gr

    def respond(query: str, sources_text: str):
        sources = parse_sources_text(sources_text)
        try:
            raw = run_model(query, sources, client=client)
        except Exception as exc:  # noqa: BLE001 - surface backend errors in UI
            return f"Backend error: {exc}", "Backend unavailable."
        result = evaluate_live_response(raw, query, list(sources))
        return raw, _panel_markdown(result)

    def load_preset(name: str):
        example = get_demo_example(name) or DEMO_EXAMPLES[0]
        return example["query"], format_sources_text(example["sources"])

    with gr.Blocks(
        theme=gr.themes.Soft(primary_hue="slate", neutral_hue="slate"),
        title="Kurisu-4B-Research",
    ) as demo:
        gr.Markdown(
            "# Kurisu-4B-Research\n"
            "Evidence-grounded research with **live deterministic verification**. "
            "Every response is scored by `eval.verifier` — format, citations, "
            "and verbatim quotes. No LLM-as-a-judge."
        )
        preset = gr.Dropdown(
            choices=[e["name"] for e in DEMO_EXAMPLES],
            value=DEMO_EXAMPLES[0]["name"],
            label="Demo example (one click)",
        )
        query_box = gr.Textbox(label="Query", lines=2)
        sources_box = gr.Textbox(
            label="Sources ([S1], [S2], ... one block per source)", lines=8
        )
        preset.change(load_preset, preset, [query_box, sources_box])
        run_button = gr.Button("Ask Kurisu", variant="primary")
        output_box = gr.Textbox(label="Model output", lines=14)
        panel_box = gr.Markdown(label="Verification panel")
        run_button.click(respond, [query_box, sources_box], [output_box, panel_box])
        demo.load(
            load_preset,
            gr.State(DEMO_EXAMPLES[0]["name"]),
            [query_box, sources_box],
        )
    return demo


def main() -> int:
    demo = build_demo()
    demo.launch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
