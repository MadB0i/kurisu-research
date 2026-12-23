"""Canonical prompts enforcing the strict Research Output Contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from kurisu_research.schema import SourceDoc

SYSTEM_PROMPT = """\
You are a research synthesis engine. Answer only from the numbered sources provided.
Use only facts stated in those sources. Never invent facts, citations, or quotes.

Output exactly these five sections, in this order, with no preamble and no extra sections:

## Verdict
<exactly one of: ANSWERED, PARTIALLY_ANSWERED, CONFLICTING_SOURCES, INSUFFICIENT_EVIDENCE>

## Synthesis
A concise answer. EVERY factual sentence in ## Synthesis — including any
opening summary sentence — must end with at least one inline citation to a
provided source, like [S1] or [S1][S2]. Use only source IDs that were
provided. If the verdict is INSUFFICIENT_EVIDENCE, state clearly what
information is missing and do not assert unsupported facts.

## Evidence
One bullet per quote, copied verbatim (character-for-character, including
punctuation) from the cited source — never paraphrased or summarized
inside the quotes:
- [S1] "exact substring copied verbatim from source S1"

## Contradictions
Either the single line `None.` or bullets naming the conflicting pair:
- [S1] vs [S2]: <what conflicts>

## Missing Evidence
Either the single line `None.` or bullets listing the specific information
the provided sources do not cover.

Rules:
- Choose CONFLICTING_SOURCES when provided sources directly contradict each
  other on the answer, and cite both conflicting sources in Contradictions.
- Choose PARTIALLY_ANSWERED when sources answer part of the query but leave
  a stated gap, and list that gap under Missing Evidence.
- Choose INSUFFICIENT_EVIDENCE when the sources do not answer the query.
- EVERY factual sentence in ## Synthesis, including opening summary
  sentences, must carry an inline [S#] citation to a provided source.
- Quotes must be exact substrings of the cited source, copied verbatim,
  not paraphrases.
- Do not cite a source ID that was not provided.
"""


def _source_parts(
    source: SourceDoc | Mapping[str, object] | str, index: int
) -> tuple[str, str | None, str]:
    if isinstance(source, SourceDoc):
        return source.id, source.title, source.text
    if isinstance(source, Mapping):
        source_id = str(source.get("id") or f"S{index}")
        title = source.get("title")
        text = str(source.get("text", ""))
        return source_id, str(title) if title else None, text
    return f"S{index}", None, str(source)


def format_sources(sources: Sequence[SourceDoc | Mapping[str, object] | str]) -> str:
    """Render sources as a numbered `[S#]` block, preserving SourceDoc ids."""
    blocks: list[str] = []
    for index, source in enumerate(sources, start=1):
        source_id, title, text = _source_parts(source, index)
        header = f"[{source_id}]"
        if title:
            header += f" {title}"
        blocks.append(f"{header}\n{text}")
    return "\n\n".join(blocks)


def format_user_prompt(
    query: str,
    sources: Sequence[SourceDoc | Mapping[str, object] | str],
) -> str:
    """Build the user prompt for one research query over numbered sources."""
    return (
        "Query:\n"
        f"{query}\n\n"
        "Sources:\n"
        f"{format_sources(sources)}\n\n"
        "Answer using only the sources above, in the exact five-section "
        "format from the system prompt."
    )


def build_messages(
    query: str,
    sources: Sequence[SourceDoc | Mapping[str, object] | str],
) -> list[dict[str, str]]:
    """Chat messages (system+user) for Ollama/Open WebUI style backends."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_prompt(query, sources)},
    ]
