"""Schemas for research tasks, model output, and verification reports."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Verdict(str, Enum):
    ANSWERED = "ANSWERED"
    PARTIALLY_ANSWERED = "PARTIALLY_ANSWERED"
    CONFLICTING_SOURCES = "CONFLICTING_SOURCES"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


SOURCE_ID_PATTERN = r"^S\d+$"


class SourceDoc(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    id: str = Field(pattern=SOURCE_ID_PATTERN, examples=["S1"])
    title: str | None = None
    text: str = Field(min_length=1)


class ResearchTask(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    task_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    sources: list[SourceDoc] = Field(min_length=1)
    expected_verdict: Verdict | None = None
    expected_conflicting_sources: list[str] = Field(default_factory=list)
    mode: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_sources(self) -> ResearchTask:
        ids = [source.id for source in self.sources]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate source ids in task")
        unknown = [s for s in self.expected_conflicting_sources if s not in set(ids)]
        if unknown:
            raise ValueError(f"expected_conflicting_sources not in sources: {unknown}")
        return self

    @property
    def source_ids(self) -> set[str]:
        return {source.id for source in self.sources}


class ClaimEvidence(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    source_id: str
    quote: str = Field(min_length=1)


class ContradictionItem(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    source_ids: list[str] = Field(default_factory=list)
    description: str = ""


class ResearchOutput(BaseModel):
    """Parsed structured form of one raw model response (see eval.parser)."""

    model_config = ConfigDict(extra="ignore")

    verdict: Verdict | None = None
    verdict_raw: str | None = None
    synthesis: str = ""
    evidence: list[ClaimEvidence] = Field(default_factory=list)
    contradictions: list[ContradictionItem] = Field(default_factory=list)
    contradictions_raw: str = ""
    contradictions_is_none: bool = False
    missing_evidence: list[str] = Field(default_factory=list)
    missing_evidence_raw: str = ""
    missing_evidence_is_none: bool = False
    sections_present: list[str] = Field(default_factory=list)
    sections_in_order: bool = False
    sections_raw: dict[str, str] = Field(default_factory=dict)
    parse_errors: list[str] = Field(default_factory=list)
    raw: str = ""

    @property
    def abstained(self) -> bool:
        return self.verdict is Verdict.INSUFFICIENT_EVIDENCE


class VerificationReport(BaseModel):
    model_config = ConfigDict(extra="ignore")

    task_id: str | None = None
    format_compliance: float = Field(ge=0.0, le=1.0)
    citation_validity: float = Field(ge=0.0, le=1.0)
    quote_grounding: float = Field(ge=0.0, le=1.0)
    verdict_accuracy: float = Field(ge=0.0, le=1.0)
    contradiction_recall: float = Field(ge=0.0, le=1.0)
    claim_citation_coverage: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=1.0)
    passed: bool
    failures: list[str] = Field(default_factory=list)

    @property
    def reward(self) -> float:
        """GRPO/RLVR reward alias for overall_score."""
        return self.overall_score

    @property
    def scores(self) -> dict[str, float]:
        return {
            "format_compliance": self.format_compliance,
            "citation_validity": self.citation_validity,
            "quote_grounding": self.quote_grounding,
            "verdict_accuracy": self.verdict_accuracy,
            "contradiction_recall": self.contradiction_recall,
            "claim_citation_coverage": self.claim_citation_coverage,
        }
