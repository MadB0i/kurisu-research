"""Kurisu Research: evidence-grounded, citation-verified synthesis."""

from kurisu_research.prompts import SYSTEM_PROMPT, format_user_prompt
from kurisu_research.schema import (
    ClaimEvidence,
    ContradictionItem,
    ResearchOutput,
    ResearchTask,
    SourceDoc,
    Verdict,
    VerificationReport,
)

__all__ = [
    "SYSTEM_PROMPT",
    "ClaimEvidence",
    "ContradictionItem",
    "ResearchOutput",
    "ResearchTask",
    "SourceDoc",
    "Verdict",
    "VerificationReport",
    "format_user_prompt",
]

__version__ = "0.1.0"
