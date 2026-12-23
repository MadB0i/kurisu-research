"""Deterministic evaluation: strict parser and programmatic verifier."""

from eval.parser import REQUIRED_SECTIONS, extract_citations, parse_output
from eval.verifier import compute_reward, load_tasks

__all__ = [
    "REQUIRED_SECTIONS",
    "compute_reward",
    "extract_citations",
    "load_tasks",
    "parse_output",
]
