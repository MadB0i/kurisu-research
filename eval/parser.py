"""Strict deterministic parser for the Research Output Contract.

Parses raw model text into a ResearchOutput. Never raises on malformed
model output: problems are recorded in ``ResearchOutput.parse_errors``
(and surfaced as verifier failures) so a bad completion yields a low
reward instead of crashing training or evaluation.
"""

from __future__ import annotations

import re

from kurisu_research.schema import (
    ClaimEvidence,
    ContradictionItem,
    ResearchOutput,
    Verdict,
)

REQUIRED_SECTIONS: list[str] = [
    "Verdict",
    "Synthesis",
    "Evidence",
    "Contradictions",
    "Missing Evidence",
]

_SECTION_BY_LOWER = {name.lower(): name for name in REQUIRED_SECTIONS}
_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_CITATION_RE = re.compile(r"\[([A-Za-z]+\d+)\]")
_EVIDENCE_LINE_RE = re.compile(
    r'^\s*[-*]\s*\[([^\]]+)\]\s*["\u201c](.*)["\u201d]\s*$'
)
_BULLET_RE = re.compile(r"^\s*[-*]\s*(.*)$")


def extract_citations(text: str) -> list[str]:
    """Return every bracketed source-style citation id, in order of appearance."""
    return [match.strip() for match in _CITATION_RE.findall(text)]


_QUOTE_CHARS_RE = re.compile(r"[\u2018\u2019\u201c\u201d\u00ab\u00bb\"']")
_DASH_CHARS_RE = re.compile(r"[\u2013\u2014\u2212-]")
_DIGIT_DASH_RE = re.compile(r"(?<=\d)\s*-\s*(?=\d)")


def normalize_for_comparison(text: str) -> str:
    """Normalize whitespace, quote characters, and dash variants only.

    Used solely for verbatim quote grounding: every quote character
    becomes a straight single quote (so inner double quotes escaped
    as single quotes still match), dash variants become ``-``, spaces
    around dashes between digits are removed (``1 –5`` -> ``1-5``),
    and comparison is case-insensitive. Words/punctuation are
    otherwise untouched, so paraphrases and spliced quotes from
    other sources still fail grounding.
    """
    replaced = _DASH_CHARS_RE.sub("-", str(text))
    replaced = _DIGIT_DASH_RE.sub("-", replaced)
    replaced = _QUOTE_CHARS_RE.sub("'", replaced)
    # Case-insensitive comparison: a quote differing only by the
    # capitalization of its first letter (a common extraction artifact)
    # is still the verbatim text. Words must otherwise match exactly,
    # so spliced/paraphrased quotes still fail.
    return re.sub(r"\s+", " ", replaced).strip().casefold()


def _is_none_body(body: str) -> bool:
    return body.strip().rstrip(".").strip().lower() == "none"


def _bullet_text(line: str) -> str:
    match = _BULLET_RE.match(line)
    return (match.group(1) if match else line).strip()


def parse_output(raw: str) -> ResearchOutput:
    """Parse raw model output into a ResearchOutput (never raises)."""
    parse_errors: list[str] = []
    headings = list(_HEADING_RE.finditer(raw))

    if headings:
        preamble = raw[: headings[0].start()]
        if preamble.strip():
            parse_errors.append("preamble_before_first_section")
    elif raw.strip():
        parse_errors.append("no_sections_found")

    bodies: dict[str, str] = {}
    sections_present: list[str] = []
    for index, heading in enumerate(headings):
        title = heading.group(1).strip()
        canonical = _SECTION_BY_LOWER.get(title.lower())
        if canonical is None:
            parse_errors.append(f"unknown_section:{title}")
            continue
        sections_present.append(canonical)
        end = headings[index + 1].start() if index + 1 < len(headings) else len(raw)
        if canonical in bodies:
            parse_errors.append(f"duplicate_section:{canonical}")
            continue
        bodies[canonical] = raw[heading.end() : end].strip()

    unique_present = set(sections_present)
    sections_in_order = sections_present == [
        name for name in REQUIRED_SECTIONS if name in unique_present
    ]

    # --- Verdict ---
    verdict_body = bodies.get("Verdict", "")
    verdict_lines = [line.strip() for line in verdict_body.splitlines() if line.strip()]
    verdict_raw = verdict_lines[0] if verdict_lines else None
    verdict: Verdict | None = None
    if verdict_raw is not None:
        candidate = verdict_raw.strip("`* ").upper()
        try:
            verdict = Verdict(candidate)
        except ValueError:
            parse_errors.append(f"invalid_verdict:{verdict_raw}")
    if len(verdict_lines) > 1:
        parse_errors.append("verdict_section_extra_content")

    # --- Synthesis ---
    synthesis = bodies.get("Synthesis", "")

    # --- Evidence ---
    evidence_body = bodies.get("Evidence", "")
    evidence: list[ClaimEvidence] = []
    if evidence_body and not _is_none_body(evidence_body):
        for line in evidence_body.splitlines():
            if not line.strip():
                continue
            match = _EVIDENCE_LINE_RE.match(line)
            if match is None:
                parse_errors.append(f"malformed_evidence_line:{line.strip()}")
                continue
            evidence.append(
                ClaimEvidence(source_id=match.group(1).strip(), quote=match.group(2).strip())
            )

    # --- Contradictions ---
    contradictions_body = bodies.get("Contradictions", "")
    contradictions_is_none = _is_none_body(contradictions_body)
    contradictions: list[ContradictionItem] = []
    if contradictions_body and not contradictions_is_none:
        for line in contradictions_body.splitlines():
            if not line.strip():
                continue
            text = _bullet_text(line)
            description = text.split(":", 1)[1].strip() if ":" in text else text
            contradictions.append(
                ContradictionItem(
                    source_ids=extract_citations(text),
                    description=description,
                )
            )

    # --- Missing Evidence ---
    missing_body = bodies.get("Missing Evidence", "")
    missing_is_none = _is_none_body(missing_body)
    missing: list[str] = []
    if missing_body and not missing_is_none:
        for line in missing_body.splitlines():
            if line.strip():
                missing.append(_bullet_text(line))

    return ResearchOutput(
        verdict=verdict,
        verdict_raw=verdict_raw,
        synthesis=synthesis,
        evidence=evidence,
        contradictions=contradictions,
        contradictions_raw=contradictions_body,
        contradictions_is_none=contradictions_is_none,
        missing_evidence=missing,
        missing_evidence_raw=missing_body,
        missing_evidence_is_none=missing_is_none,
        sections_present=sections_present,
        sections_in_order=sections_in_order,
        sections_raw=bodies,
        parse_errors=parse_errors,
        raw=raw,
    )
