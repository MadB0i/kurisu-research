"""Programmatic hard-case generator (traps, partials, contradictions).

Transforms clean multi-document ResearchTasks into balanced stress
tests. Every transform returns a new task with sources renumbered
S1.. in their final order, with supporting/conflicting references
remapped to the new IDs, so downstream code never tracks stale IDs.
"""

from __future__ import annotations

import heapq
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from data.corpora import document_hash, normalize_whitespace
from kurisu_research.schema import ResearchTask, SourceDoc, Verdict


@dataclass(frozen=True)
class _Doc:
    old_id: str | None
    title: str | None
    text: str


_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Distractors longer than this never enter a task via padding/traps:
# full papers must not bleed into other tasks' prompt budgets.
MAX_DISTRACTOR_CHARS = 1800


@lru_cache(maxsize=65536)
def _tokens(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall(text.lower()))


def _coerce_pool_sources(pool: Sequence[object] | None) -> list[_Doc]:
    """Flatten a distractor pool (docs/strs/dicts/tasks) to candidate docs."""
    docs: list[_Doc] = []
    for item in pool or []:
        if isinstance(item, SourceDoc):
            docs.append(_Doc(item.id, item.title, normalize_whitespace(item.text)))
        elif isinstance(item, ResearchTask):
            docs.extend(
                _Doc(source.id, source.title, normalize_whitespace(source.text))
                for source in item.sources
            )
        elif isinstance(item, str):
            docs.append(_Doc(None, None, normalize_whitespace(item)))
        elif isinstance(item, dict):
            text = item.get("text") or item.get("content") or item.get("body") or ""
            docs.append(
                _Doc(
                    str(item["id"]) if item.get("id") else None,
                    str(item["title"]) if item.get("title") else None,
                    normalize_whitespace(str(text)),
                )
            )
        elif hasattr(item, "text"):  # duck-typed doc-like objects
            docs.append(
                _Doc(
                    str(getattr(item, "id", "")) or None,
                    getattr(item, "title", None),
                    normalize_whitespace(str(item.text)),
                )
            )
    return [doc for doc in docs if doc.text]


def _rank_distractors(
    candidates: list[_Doc],
    query: str,
    exclude_hashes: set[str],
    limit: int,
    max_chars: int = MAX_DISTRACTOR_CHARS,
) -> list[_Doc]:
    """Topically rank concise candidates by token overlap (deterministic)."""
    if limit <= 0:
        return []
    query_tokens = _tokens(query)
    scored: list[tuple[int, str, _Doc]] = []
    seen: set[str] = set()
    for doc in candidates:
        if len(doc.text) > max_chars:
            continue
        text_hash = document_hash(doc.text)
        if text_hash in exclude_hashes or text_hash in seen:
            continue
        seen.add(text_hash)
        overlap = len(query_tokens & _tokens(doc.text))
        scored.append((-overlap, doc.text, doc))
    top = heapq.nsmallest(limit, scored, key=lambda row: (row[0], row[1]))
    return [doc for _, _, doc in top]


def _original_docs(task: ResearchTask) -> list[_Doc]:
    return [
        _Doc(source.id, source.title, normalize_whitespace(source.text))
        for source in task.sources
    ]


def _gold_ids(
    task: ResearchTask, supporting_ids: Sequence[str] | None
) -> list[str]:
    if supporting_ids:
        return list(supporting_ids)
    if task.supporting_source_ids:
        return list(task.supporting_source_ids)
    return [source.id for source in task.sources]


def _renumbered_task(
    base: ResearchTask,
    docs: list[_Doc],
    *,
    task_id: str,
    query: str,
    expected_verdict: Verdict,
    supporting_old_ids: Sequence[str | None],
    conflicting_old_ids: Sequence[str | None] = (),
    mode: str | None = None,
    extra_tags: Sequence[str] = (),
    extra_metadata: dict[str, str] | None = None,
) -> ResearchTask:
    old_to_new: dict[str, str] = {}
    sources: list[SourceDoc] = []
    for doc in docs:
        new_id = f"S{len(sources) + 1}"
        sources.append(SourceDoc(id=new_id, title=doc.title, text=doc.text))
        if doc.old_id is not None:
            old_to_new[doc.old_id] = new_id

    def remap(ids: Sequence[str | None]) -> list[str]:
        out: list[str] = []
        for old in ids:
            if old is not None and old in old_to_new and old_to_new[old] not in out:
                out.append(old_to_new[old])
        return out

    tags = list(dict.fromkeys([*base.tags, *extra_tags]))
    metadata = {**base.metadata, **(extra_metadata or {})}
    return ResearchTask(
        task_id=task_id,
        query=normalize_whitespace(query),
        sources=sources,
        expected_verdict=expected_verdict,
        expected_conflicting_sources=remap(conflicting_old_ids),
        supporting_source_ids=remap(supporting_old_ids),
        mode=mode or base.mode,
        domain=base.domain,
        origin=base.origin,
        difficulty=base.difficulty,
        tags=tags,
        metadata=metadata,
    )


def make_unanswerable_trap(
    task: ResearchTask,
    distractor_pool: Sequence[object] | None = None,
    supporting_ids: Sequence[str] | None = None,
    max_distractors: int = 2,
) -> ResearchTask:
    """Drop gold supporting source(s); keep/inject near-miss distractors.

    The result should be answered with INSUFFICIENT_EVIDENCE: a model
    that hallucinates from the remaining topical sources fails.
    """
    gold = set(_gold_ids(task, supporting_ids))
    kept = [doc for doc in _original_docs(task) if doc.old_id not in gold]
    exclude = {document_hash(doc.text) for doc in kept}
    exclude |= {
        document_hash(doc.text) for doc in _original_docs(task) if doc.old_id in gold
    }
    injected = _rank_distractors(
        _coerce_pool_sources(distractor_pool), task.query, exclude, max_distractors
    )
    docs = kept + injected
    if not docs:
        raise ValueError(
            "unanswerable trap would have no sources: keep a non-gold source "
            "or supply at least one distractor"
        )
    task_id = task.task_id
    if not task_id.endswith("-unanswerable"):
        task_id = f"{task_id}-unanswerable"
    return _renumbered_task(
        task,
        docs,
        task_id=task_id,
        query=task.query,
        expected_verdict=Verdict.INSUFFICIENT_EVIDENCE,
        supporting_old_ids=(),
        mode="unanswerable_trap",
        extra_tags=("trap", "unanswerable"),
        extra_metadata={"dropped_supporting_ids": ",".join(sorted(gold))},
    )


def make_partial_evidence_case(task_a: ResearchTask, task_b: ResearchTask) -> ResearchTask:
    """Combine two sub-questions; withhold evidence for sub-question B only."""
    query_a = normalize_whitespace(task_a.query)
    query_b = normalize_whitespace(task_b.query)
    compound = f"{query_a} {query_b}"
    task_id = f"{task_a.task_id}+{task_b.task_id}-partial"
    return _renumbered_task(
        task_a,
        _original_docs(task_a),
        task_id=task_id,
        query=compound,
        expected_verdict=Verdict.PARTIALLY_ANSWERED,
        supporting_old_ids=_gold_ids(task_a, None),
        mode="partial_evidence",
        extra_tags=("partial",),
        extra_metadata={
            "withheld_query": query_b,
            "withheld_task_id": task_b.task_id,
        },
    )


def make_contradiction_case(
    task: ResearchTask,
    conflicting_source: object,
    anchor_source_id: str | None = None,
) -> ResearchTask:
    """Inject a conflicting source; record the expected conflicting pair.

    The pair is (anchor source, injected source), remapped to their
    final IDs and stored in both ``expected_conflicting_sources`` and
    ``expected_contradiction_pairs``. The anchor defaults to the first
    supporting/original source.
    """
    pool = _coerce_pool_sources([conflicting_source])
    if not pool:
        raise ValueError("conflicting_source contains no usable text")
    conflicting = pool[0]
    sid_a_old = anchor_source_id or _gold_ids(task, None)[0]
    sid_a_doc = next(doc for doc in _original_docs(task) if doc.old_id == sid_a_old)
    if document_hash(conflicting.text) == document_hash(sid_a_doc.text):
        raise ValueError("conflicting source duplicates the source it should contradict")
    docs = _original_docs(task) + [conflicting]
    sid_b_new = f"S{len(docs)}"
    task_id = task.task_id
    if not task_id.endswith("-contradiction"):
        task_id = f"{task_id}-contradiction"
    result = _renumbered_task(
        task,
        docs,
        task_id=task_id,
        query=task.query,
        expected_verdict=Verdict.CONFLICTING_SOURCES,
        supporting_old_ids=[*_gold_ids(task, None), None],
        conflicting_old_ids=(sid_a_old, None),
        mode="direct_contradiction",
        extra_tags=("contradiction",),
    )
    # The injected doc has no old id for remapping; set its new id directly.
    sid_a_new = result.expected_conflicting_sources[0]
    result.expected_conflicting_sources = [sid_a_new, sid_b_new]
    result.expected_contradiction_pairs = [[sid_a_new, sid_b_new]]
    if sid_b_new not in result.supporting_source_ids:
        result.supporting_source_ids = [*result.supporting_source_ids, sid_b_new]
    return result


def shuffle_and_pad_sources(
    task: ResearchTask,
    distractor_pool: Sequence[object] | None = None,
    seed: int = 42,
    max_distractors: int = 3,
    max_distractor_chars: int = MAX_DISTRACTOR_CHARS,
) -> ResearchTask:
    """Inject ranked distractors, then deterministically shuffle + renumber.

    Supporting and conflicting IDs are remapped to the shuffled order so
    gold evidence is no longer predictably at [S1]. Distractors longer
    than max_distractor_chars are never injected.
    """
    exclude = {document_hash(doc.text) for doc in _original_docs(task)}
    injected = _rank_distractors(
        _coerce_pool_sources(distractor_pool),
        task.query,
        exclude,
        max_distractors,
        max_chars=max_distractor_chars,
    )
    docs = _original_docs(task) + injected
    random.Random(seed).shuffle(docs)
    expected = task.expected_verdict or Verdict.ANSWERED
    return _renumbered_task(
        task,
        docs,
        task_id=task.task_id,
        query=task.query,
        expected_verdict=expected,
        supporting_old_ids=_gold_ids(task, None),
        conflicting_old_ids=task.expected_conflicting_sources,
        mode=task.mode,
        extra_tags=("shuffled",),
    )


_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
_ANTONYMS: tuple[tuple[str, str], ...] = (
    ("increase", "decrease"),
    ("increased", "decreased"),
    ("above", "below"),
    ("before", "after"),
    ("more", "less"),
    ("approved", "rejected"),
    ("effective", "ineffective"),
    ("safe", "unsafe"),
    ("open", "closed"),
)


def _perturb_number(token: str, rng: random.Random) -> str:
    is_decimal = "." in token
    plain = token.replace(",", "")
    value = float(plain)
    if not is_decimal and 1900 <= value <= 2099:
        delta = rng.choice([d for d in range(-7, 8) if d != 0])
        return str(int(value) + delta)
    if value == 0:
        return "10" if is_decimal else "1"
    if is_decimal:
        decimals = len(token.split(".", 1)[1])
        factor = rng.choice([0.5, 1.5, 2.0])
        return f"{value * factor:.{decimals}f}"
    delta = max(1, round(abs(value) * rng.choice([0.2, 0.25, 0.5])))
    direction = rng.choice([-1, 1])
    result = int(value) + direction * delta
    if result < 0:
        result = int(value) + delta
    if "," in token:
        return f"{result:,}"
    return str(result)


def _flip_polarity(text: str) -> str | None:
    lowered = text.lower()
    for positive, negative in [
        (" is not ", " is "),
        (" are not ", " are "),
        (" was not ", " was "),
        (" were not ", " were "),
        (" does not ", " does "),
        (" do not ", " do "),
    ]:
        idx = lowered.find(positive)
        if idx != -1:
            return text[:idx] + negative + text[idx + len(positive) :]
    for positive, negative in [
        (" is ", " is not "),
        (" are ", " are not "),
        (" was ", " was not "),
        (" were ", " were not "),
    ]:
        idx = lowered.find(positive)
        if idx != -1:
            return text[:idx] + negative + text[idx + len(positive) :]
    for first, second in _ANTONYMS:
        match = re.search(rf"\b{first}\b", lowered)
        if match:
            replacement = second
            if match.group(0)[:1].isupper():
                replacement = second.capitalize()
            return text[: match.start()] + replacement + text[match.end() :]
        match = re.search(rf"\b{second}\b", lowered)
        if match:
            replacement = first
            if match.group(0)[:1].isupper():
                replacement = first.capitalize()
            return text[: match.start()] + replacement + text[match.end() :]
    return None


def synthesize_conflicting_source(
    source: SourceDoc | str,
    seed: int = 42,
) -> SourceDoc:
    """Create a coherent conflicting copy of a source (deterministic).

    Flips a number/date when present, otherwise flips polarity
    (negation or a curated antonym). The result keeps the topic and
    wording of the original so the pair reads as a genuine conflict.
    """
    if isinstance(source, SourceDoc):
        text, title = source.text, source.title
    else:
        text, title = str(source), None
    text = normalize_whitespace(text)
    rng = random.Random(seed + (sum(text.encode("utf-8")) % 10000))
    flipped: str | None = None
    numbers = list(_NUMBER_RE.finditer(text))
    if numbers:
        match = rng.choice(numbers)
        replacement = _perturb_number(match.group(0), rng)
        if replacement != match.group(0):
            flipped = text[: match.start()] + replacement + text[match.end() :]
    if flipped is None:
        flipped = _flip_polarity(text)
    if flipped is None:
        for idx, month in enumerate(_MONTHS):
            if month in text:
                flipped = text.replace(month, _MONTHS[(idx + 1) % 12], 1)
                break
    if flipped is None or normalize_whitespace(flipped) == text:
        raise ValueError(f"cannot synthesize a conflict from source: {text[:80]!r}")
    return SourceDoc(id="S999", title=title, text=normalize_whitespace(flipped))


def make_synthetic_contradiction_case(
    task: ResearchTask,
    seed: int = 42,
) -> ResearchTask:
    """Contradiction case via a perturbed copy of a gold source.

    Gold sources are tried in order until one can be flipped cleanly
    (some fragments, e.g. one-word headings, carry no flippable fact).
    """
    last_error: ValueError | None = None
    result = None
    for gold_id in _gold_ids(task, None):
        gold = next(s for s in task.sources if s.id == gold_id)
        try:
            conflicting = synthesize_conflicting_source(gold, seed=seed)
        except ValueError as exc:
            last_error = exc
            continue
        result = make_contradiction_case(task, conflicting, anchor_source_id=gold.id)
        break
    if result is None:
        raise ValueError(f"no gold source could be flipped: {last_error}")
    if "synthetic_conflict" not in result.tags:
        result.tags = [*result.tags, "synthetic_conflict"]
    return result
