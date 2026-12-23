"""Normalized ingestion layer: raw records -> ResearchTask objects.

Local JSONL ingestion always works offline. Hugging Face `datasets`
adapters are optional and imported lazily, so `datasets` is never a
base dependency. Source IDs are assigned deterministically (S1, S2,
...) in document order; identical documents (by normalized text) are
deduplicated; every document gets a SHA-256 content hash.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from kurisu_research.schema import ResearchTask, SourceDoc, Verdict

SUPPORTED_HF_DATASETS = ("scifact", "qasper", "pubmed_qa", "hotpot_qa", "squad_v2")

# Canonical Hub repo ids (datasets>=4 requires namespace/name; bare
# script-era names like "squad_v2" no longer resolve).
HF_REPO_IDS: dict[str, str] = {
    "scifact": "allenai/scifact",
    "qasper": "allenai/qasper",
    "pubmed_qa": "qiaojin/PubMedQA",
    "hotpot_qa": "hotpotqa/hotpot_qa",
    "squad_v2": "rajpurkar/squad_v2",
}

# Default subset/config name where the canonical repo needs one.
HF_DATASET_CONFIGS: dict[str, str] = {
    "pubmed_qa": "pqa_labeled",
    "hotpot_qa": "distractor",
}

# Repos whose main revision is a legacy dataset script (unsupported by
# datasets>=4) are read from the Hub's parquet-conversion revision.
HF_DATASET_REVISIONS: dict[str, str] = {
    "qasper": "refs/convert/parquet",
}

_SCIFACT_PARQUET_BASE = (
    "https://huggingface.co/datasets/allenai/scifact/resolve/"
    "refs%2Fconvert%2Fparquet"
)

_WHITESPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^\w\s]", re.UNICODE)
_SENTENCE_RE = re.compile(r"[^.!?]+(?:[.!?]+|$)")
DEFAULT_MAX_DOC_CHARS = 1800


def normalize_whitespace(text: str) -> str:
    """Collapse all whitespace runs (incl. newlines) to single spaces."""
    return _WHITESPACE_RE.sub(" ", str(text)).strip()


def normalize_query_text(text: str) -> str:
    """Aggressive query normalization for leakage grouping/hashing."""
    lowered = _NON_WORD_RE.sub(" ", str(text).lower())
    return _WHITESPACE_RE.sub(" ", lowered).strip()


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for match in _SENTENCE_RE.finditer(text):
        segment = match.group(0)
        stripped = segment.strip()
        if not stripped:
            continue
        start = match.start() + (len(segment) - len(segment.lstrip()))
        spans.append((start, start + len(stripped)))
    return spans


def truncate_to_sentences(text: str, max_chars: int = DEFAULT_MAX_DOC_CHARS) -> str:
    """Truncate to complete sentences within max_chars (whitespace-normalized).

    Leading complete sentences are kept whole. If even the first
    sentence exceeds the cap, fall back to a word-boundary cut.
    """
    normalized = normalize_whitespace(text)
    if len(normalized) <= max_chars:
        return normalized
    kept: list[str] = []
    total = 0
    for start, end in _sentence_spans(normalized):
        sentence = normalized[start:end]
        needed = len(sentence) if not kept else len(sentence) + 1
        if total + needed > max_chars:
            break
        kept.append(sentence)
        total += needed
    if kept:
        return " ".join(kept)
    cut = normalized.rfind(" ", 0, max_chars + 1)
    return normalized[: cut if cut > 0 else max_chars].rstrip()


def truncate_doc_text(
    text: str,
    max_chars: int = DEFAULT_MAX_DOC_CHARS,
    *,
    evidence: str | None = None,
) -> str:
    """Truncate a doc to max_chars without cutting away gold evidence.

    When an evidence substring is present, keep the complete sentences
    overlapping it (expanding outward while they fit) instead of
    simply taking the document prefix.
    """
    normalized = normalize_whitespace(text)
    if len(normalized) <= max_chars:
        return normalized
    ev = normalize_whitespace(evidence or "")
    if not ev or ev not in normalized:
        return truncate_to_sentences(normalized, max_chars)
    spans = _sentence_spans(normalized)
    ev_start = normalized.index(ev)
    ev_end = ev_start + len(ev)
    overlapping = [
        i for i, (s, e) in enumerate(spans) if s < ev_end and e > ev_start
    ]
    if not overlapping:
        return truncate_to_sentences(normalized, max_chars)
    lo = overlapping[0]
    hi = overlapping[-1]

    def window(a: int, b: int) -> str:
        return normalized[spans[a][0] : spans[b][1]]

    if len(window(lo, hi)) > max_chars:
        # Evidence sentences alone overflow: keep leading evidence sentences.
        return truncate_to_sentences(window(lo, hi), max_chars)
    while True:
        grew = False
        if lo > 0 and len(window(lo - 1, hi)) <= max_chars:
            lo -= 1
            grew = True
        if hi < len(spans) - 1 and len(window(lo, hi + 1)) <= max_chars:
            hi += 1
            grew = True
        if not grew:
            return window(lo, hi)


# Backwards-friendly alias describing the protected-evidence behavior.
truncate_preserving_evidence = truncate_doc_text


@lru_cache(maxsize=65536)
def document_hash(text: str) -> str:
    """SHA-256 of the whitespace-normalized document text (cached)."""
    return hashlib.sha256(normalize_whitespace(text).encode("utf-8")).hexdigest()


def query_hash(text: str) -> str:
    """SHA-256 of the aggressively normalized query text."""
    return hashlib.sha256(normalize_query_text(text).encode("utf-8")).hexdigest()


def source_document_hash(source: SourceDoc) -> str:
    return document_hash(source.text)


def task_document_hashes(task: ResearchTask) -> list[str]:
    return [source_document_hash(source) for source in task.sources]


def task_query_hash(task: ResearchTask) -> str:
    return query_hash(task.query)


def _first(record: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, ""):
            return record[key]
    return None


def _coerce_source(
    source: Any,
) -> tuple[str | None, str | None, str]:
    """Return (old_id, title, cleaned_text) for a raw source/doc value."""
    if isinstance(source, SourceDoc):
        return source.id, source.title, normalize_whitespace(source.text)
    if isinstance(source, Mapping):
        old_id = _first(source, "id", "source_id", "doc_id")
        title = _first(source, "title", "name")
        text = _first(source, "text", "content", "body", "document", "context", "abstract")
        return (
            str(old_id) if old_id is not None else None,
            normalize_whitespace(str(title)) if title else None,
            normalize_whitespace(str(text or "")),
        )
    return None, None, normalize_whitespace(str(source))


def _build_task(
    *,
    task_id: str,
    query: str,
    raw_sources: Sequence[Any],
    expected_verdict: str | Verdict | None = None,
    supporting_old_ids: Sequence[Any] | None = None,
    conflicting_old_ids: Sequence[Any] | None = None,
    mode: str | None = None,
    domain: str = "general",
    origin: str = "manual",
    difficulty: str = "medium",
    tags: Sequence[str] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> ResearchTask:
    """Assemble a ResearchTask: dedupe docs, assign S1.. ids, remap gold refs."""
    sources: list[SourceDoc] = []
    old_to_new: dict[str, str] = {}
    seen_text_hash: dict[str, str] = {}
    for position, raw in enumerate(raw_sources, start=1):
        old_id, title, text = _coerce_source(raw)
        if not text:
            continue
        text_hash = document_hash(text)
        if text_hash in seen_text_hash:
            new_id = seen_text_hash[text_hash]
        else:
            new_id = f"S{len(sources) + 1}"
            sources.append(SourceDoc(id=new_id, title=title, text=text))
            seen_text_hash[text_hash] = new_id
        old_to_new[str(old_id) if old_id is not None else f"__pos{position}"] = new_id
        old_to_new.setdefault(f"__pos{position}", new_id)

    def remap(ids: Sequence[Any] | None) -> list[str]:
        out: list[str] = []
        for value in ids or []:
            mapped = old_to_new.get(str(value))
            if mapped is not None and mapped not in out:
                out.append(mapped)
        return out

    if not sources:
        raise ValueError(f"task {task_id!r} has no usable source documents")
    verdict = Verdict(expected_verdict) if expected_verdict is not None else None
    return ResearchTask(
        task_id=str(task_id),
        query=normalize_whitespace(query),
        sources=sources,
        expected_verdict=verdict,
        expected_conflicting_sources=remap(conflicting_old_ids),
        supporting_source_ids=remap(supporting_old_ids),
        mode=mode,
        domain=str(domain or "general"),
        origin=str(origin or "manual"),
        difficulty=str(difficulty or "medium"),
        tags=[str(tag) for tag in (tags or [])],
        metadata={str(k): str(v) for k, v in (metadata or {}).items()},
    )


def record_to_task(record: Mapping[str, Any] | ResearchTask, index: int = 0) -> ResearchTask:
    """Normalize one raw local record (ResearchTask-shaped or loose) to a task."""
    if isinstance(record, ResearchTask):
        data = record.model_dump(mode="python")
        data["sources"] = [source.model_dump(mode="python") for source in record.sources]
        record = data
    raw_sources = _first(record, "sources", "documents", "docs", "evidence_docs")
    if raw_sources is None:
        context = _first(record, "context", "document", "text")
        raw_sources = [context] if context is not None else []
    if isinstance(raw_sources, (str, Mapping)):
        raw_sources = [raw_sources]
    query = _first(record, "query", "question", "claim", "prompt") or ""
    task_id = _first(record, "task_id", "id", "uid") or f"task-{index}"
    return _build_task(
        task_id=str(task_id),
        query=str(query),
        raw_sources=list(raw_sources),
        expected_verdict=record.get("expected_verdict"),
        supporting_old_ids=_first(
            record, "supporting_source_ids", "supporting_ids", "gold_source_ids"
        ),
        conflicting_old_ids=_first(
            record,
            "expected_conflicting_sources",
            "conflicting_source_ids",
            "expected_conflict_sources",
        ),
        mode=record.get("mode"),
        domain=str(record.get("domain") or "general"),
        origin=str(record.get("origin") or "manual"),
        difficulty=str(record.get("difficulty") or "medium"),
        tags=record.get("tags") or [],
        metadata=record.get("metadata") or {},
    )


def load_jsonl_tasks(path: str | Path) -> list[ResearchTask]:
    """Load and normalize ResearchTasks from a local JSONL file (offline)."""
    tasks: list[ResearchTask] = []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if line.strip():
            tasks.append(record_to_task(json.loads(line), index=index))
    return tasks


load_tasks_jsonl = load_jsonl_tasks
ingest_jsonl = load_jsonl_tasks


def extract_task(record: Mapping[str, Any]) -> ResearchTask | None:
    """Best-effort extraction of an embedded ResearchTask from a dataset record.

    Handles SFT records (``{"task": {...}}``), GRPO/benchmark wrappers, and
    bare task dumps. Returns None when no task is embedded.
    """
    inner = record.get("task")
    if isinstance(inner, Mapping) and "sources" in inner:
        try:
            return ResearchTask.model_validate(inner)
        except Exception:  # noqa: BLE001 - record may be a loose wrapper
            return None
    if {"task_id", "query", "sources"} <= set(record):
        try:
            return ResearchTask.model_validate(record)
        except Exception:  # noqa: BLE001
            return None
    return None


def record_task_id(record: Mapping[str, Any], index: int | None = None) -> str:
    task_id = record.get("task_id")
    if task_id:
        return str(task_id)
    inner = record.get("task")
    if isinstance(inner, Mapping) and inner.get("task_id"):
        return str(inner["task_id"])
    return f"record-{index}" if index is not None else "record-unknown"


# ---------------------------------------------------------------------------
# Optional Hugging Face adapters (lazy `datasets` import; no network here).
# Converters accept the common field shapes of each dataset and tolerate
# schema drift across revisions by probing several field names.
# ---------------------------------------------------------------------------


def _texts_to_sources(items: Sequence[Any]) -> list[Any]:
    sources: list[Any] = []
    for item in items:
        if isinstance(item, Mapping):
            sources.append(item)
        elif str(item).strip():
            sources.append(str(item))
    return sources


def _squad_v2_task(record: Mapping[str, Any], index: int) -> ResearchTask:
    answers = record.get("answers") or {}
    answer_texts = answers.get("text") if isinstance(answers, Mapping) else answers
    impossible = bool(record.get("is_impossible")) or not answer_texts
    return _build_task(
        task_id=str(_first(record, "id") or f"squad_v2-{index}"),
        query=str(record.get("question", "")),
        raw_sources=[str(record.get("context", ""))],
        expected_verdict=(
            Verdict.INSUFFICIENT_EVIDENCE
            if impossible
            else Verdict.ANSWERED
        ),
        supporting_old_ids=[] if impossible else ["__pos1"],
        mode="external_qa",
        origin="squad_v2",
        domain="reading_comprehension",
    )


def _pubmed_qa_task(record: Mapping[str, Any], index: int) -> ResearchTask:
    context = _texts_to_sources(list(record.get("context") or []))
    has_answer = bool(str(record.get("long_answer", "")).strip())
    return _build_task(
        task_id=str(_first(record, "id", "question_id") or f"pubmed_qa-{index}"),
        query=str(record.get("question", "")),
        raw_sources=context,
        expected_verdict=(
            Verdict.ANSWERED if has_answer and context else Verdict.INSUFFICIENT_EVIDENCE
        ),
        supporting_old_ids=[f"__pos{i}" for i in range(1, len(context) + 1)]
        if has_answer
        else [],
        mode="external_qa",
        origin="pubmed_qa",
        domain="biomedicine",
    )


def _hotpot_task(record: Mapping[str, Any], index: int) -> ResearchTask:
    context = record.get("context") or {}
    titles = list(context.get("title") or []) if isinstance(context, Mapping) else []
    sentences = list(context.get("sentences") or []) if isinstance(context, Mapping) else []
    sources: list[Any] = []
    for title, doc_sentences in zip(titles, sentences, strict=False):
        text = " ".join(str(s) for s in doc_sentences)
        sources.append({"title": str(title), "text": text})
    facts = record.get("supporting_facts") or {}
    gold_titles = set(facts.get("title") or []) if isinstance(facts, Mapping) else set()
    supporting = [
        f"__pos{i}" for i, title in enumerate(titles, start=1) if str(title) in gold_titles
    ]
    return _build_task(
        task_id=str(_first(record, "id") or f"hotpot_qa-{index}"),
        query=str(record.get("question", "")),
        raw_sources=sources,
        expected_verdict=Verdict.ANSWERED if sources else Verdict.INSUFFICIENT_EVIDENCE,
        supporting_old_ids=supporting,
        mode="external_qa",
        origin="hotpot_qa",
        domain="multi_hop_qa",
    )


def _evidence_supporting_positions(sources: Sequence[Any], evidences: Sequence[Any]) -> list[str]:
    normalized = [
        normalize_query_text(_coerce_source(source)[2]) for source in sources
    ]
    out: list[str] = []
    for evidence in evidences:
        needle = normalize_query_text(str(evidence))
        if not needle:
            continue
        for position, haystack in enumerate(normalized, start=1):
            if needle in haystack and f"__pos{position}" not in out:
                out.append(f"__pos{position}")
    return out


def _qasper_sources(record: Mapping[str, Any]) -> list[Any]:
    sources: list[Any] = []
    abstract = record.get("abstract")
    if abstract:
        sources.append({"title": str(record.get("title", "")), "text": str(abstract)})
    full_text = record.get("full_text")
    if isinstance(full_text, Mapping) and "paragraphs" in full_text:
        # Hub parquet shape: {"section_name": [...], "paragraphs": [[...]]}
        sections = list(full_text.get("section_name") or [])
        paragraphs = list(full_text.get("paragraphs") or [])
        for position, paras in enumerate(paragraphs):
            title = str(sections[position]) if position < len(sections) else ""
            body = paras if isinstance(paras, str) else " ".join(str(p) for p in paras or [])
            sources.append({"title": title, "text": body})
    elif isinstance(full_text, Mapping):
        for section, paragraphs in full_text.items():
            body = paragraphs
            if isinstance(body, (list, tuple)):
                body = " ".join(str(p) for p in body)
            sources.append({"title": str(section), "text": str(body)})
    elif isinstance(full_text, (list, tuple)):
        sources.extend(_texts_to_sources(list(full_text)))
    return sources


def _qasper_tasks(record: Mapping[str, Any], index: int) -> list[ResearchTask]:
    """One paper record holds many questions (Hub shape) -> many tasks."""
    sources = _qasper_sources(record)
    paper_id = str(_first(record, "id", "paper_id") or f"qasper-{index}")
    qas = record.get("qas")
    if isinstance(qas, Mapping):
        questions = [str(q) for q in (qas.get("question") or [])]
        answers = list(qas.get("answers") or [])
        question_ids = [str(q) for q in (qas.get("question_id") or [])]
    else:
        questions = [str(record.get("question", ""))]
        answers = list(record.get("answers") or [])
        question_ids = []
    tasks: list[ResearchTask] = []
    for qi, question in enumerate(questions):
        if not question.strip():
            continue
        entries = answers[qi] if qi < len(answers) else []
        if isinstance(entries, Mapping):
            entries = [entries]
        evidences: list[Any] = []
        unanswerable = False
        for entry in entries or []:
            if not isinstance(entry, Mapping):
                continue
            answer_field = entry.get("answer")
            candidates: list[Mapping[str, Any]] = []
            if isinstance(answer_field, Mapping):
                candidates.append(answer_field)
            elif isinstance(answer_field, list):
                candidates.extend(a for a in answer_field if isinstance(a, Mapping))
            if not candidates:
                candidates.append(entry)
            for candidate in candidates:
                if candidate.get("unanswerable"):
                    unanswerable = True
                evidences.extend(candidate.get("evidence") or [])
        # Concise evidence-grounded sources: gold evidence sections
        # (truncated without losing the evidence) + at most 3 short
        # context sections, never the whole paper.
        supporting_positions = [
            int(p.removeprefix("__pos"))
            for p in _evidence_supporting_positions(sources, evidences)
        ]
        answered = bool(sources) and not unanswerable and (bool(evidences) or not entries)
        raw_sources: list[Any] = []
        supporting: list[str] = []
        used_indexes: set[int] = set()
        for position in supporting_positions:
            _, title, text = _coerce_source(sources[position - 1])
            section_evidence = next(
                (
                    str(ev)
                    for ev in evidences
                    if normalize_query_text(str(ev)) in normalize_query_text(text)
                ),
                None,
            )
            raw_sources.append(
                {
                    "title": title,
                    "text": truncate_doc_text(
                        text, DEFAULT_MAX_DOC_CHARS, evidence=section_evidence
                    ),
                }
            )
            supporting.append(f"__pos{len(raw_sources)}")
            used_indexes.add(position)
        if supporting_positions:
            context_indexes = sorted(
                (i for i in range(1, len(sources) + 1) if i not in used_indexes),
                key=lambda i: (
                    min(abs(i - p) for p in supporting_positions),
                    len(_coerce_source(sources[i - 1])[2]),
                ),
            )
        else:
            context_indexes = sorted(
                (i for i in range(1, len(sources) + 1) if i not in used_indexes),
                key=lambda i: len(_coerce_source(sources[i - 1])[2]),
            )
        for position in context_indexes[:3]:
            _, title, text = _coerce_source(sources[position - 1])
            raw_sources.append(
                {
                    "title": title,
                    "text": truncate_doc_text(text, DEFAULT_MAX_DOC_CHARS),
                }
            )
        tasks.append(
            _build_task(
                task_id=question_ids[qi] if qi < len(question_ids) and question_ids[qi]
                else f"{paper_id}-{qi}",
                query=question,
                raw_sources=raw_sources,
                expected_verdict=(
                    Verdict.ANSWERED if answered else Verdict.INSUFFICIENT_EVIDENCE
                ),
                supporting_old_ids=supporting if answered else [],
                mode="external_qa",
                origin="qasper",
                domain="scientific_qa",
            )
        )
    return tasks


def _qasper_task(record: Mapping[str, Any], index: int) -> ResearchTask:
    tasks = _qasper_tasks(record, index)
    if not tasks:
        raise ValueError("qasper record contains no questions")
    return tasks[0]


def _scifact_task(record: Mapping[str, Any], index: int) -> ResearchTask:
    sources = _texts_to_sources(
        list(
            _first(record, "docs", "documents", "cited_docs", "evidence_docs")
            or []
        )
    )
    evidence = record.get("evidence") or {}
    gold_doc_ids: list[str] = []
    if isinstance(evidence, Mapping):
        for doc_id, judgments in evidence.items():
            labels = (
                [j.get("label") for j in judgments if isinstance(j, Mapping)]
                if isinstance(judgments, list)
                else []
            )
            if not labels or any(str(label).upper() == "SUPPORT" for label in labels):
                gold_doc_ids.append(str(doc_id))
    elif isinstance(evidence, list):
        gold_doc_ids = [str(item) for item in evidence]
    supporting = [
        f"__pos{i}"
        for i, source in enumerate(sources, start=1)
        if isinstance(source, Mapping)
        and str(_first(source, "id", "doc_id") or "") in gold_doc_ids
    ]
    return _build_task(
        task_id=str(_first(record, "id") or f"scifact-{index}"),
        query=str(_first(record, "claim", "question") or ""),
        raw_sources=sources,
        expected_verdict=Verdict.ANSWERED if sources else Verdict.INSUFFICIENT_EVIDENCE,
        supporting_old_ids=supporting,
        mode="external_qa",
        origin="scifact",
        domain="scientific_claims",
    )


HF_CONVERTERS = {
    "scifact": _scifact_task,
    "qasper": _qasper_task,
    "pubmed_qa": _pubmed_qa_task,
    "hotpot_qa": _hotpot_task,
    "squad_v2": _squad_v2_task,
}


def _convert_hf_record(
    dataset_name: str, record: Mapping[str, Any], index: int = 0
) -> list[ResearchTask]:
    """Convert one HF record to one-or-many tasks (QASPER is paper-level)."""
    try:
        converter = HF_CONVERTERS[dataset_name]
    except KeyError:
        raise ValueError(
            f"unsupported HF dataset {dataset_name!r}; supported: {sorted(HF_CONVERTERS)}"
        ) from None
    if dataset_name == "qasper":
        return _qasper_tasks(record, index)
    result = converter(record, index)
    return result if isinstance(result, list) else [result]


def hf_record_to_task(
    dataset_name: str, record: Mapping[str, Any], index: int = 0
) -> ResearchTask:
    """Convert one raw Hugging Face record to a task (no network/datasets import)."""
    return _convert_hf_record(dataset_name, record, index)[0]


def _load_scifact_tasks(
    split: str, limit: int | None, load_dataset: Any
) -> list[ResearchTask]:
    """SciFact joined claims: Hub script repo -> parquet conversion files.

    The conversion revision stores claims and corpus as separate
    parquet configs with incompatible schemas, so load both as plain
    parquet datasets and join cited/evidence docs by doc_id.
    """
    split_name = {"validation": "validation", "test": "test"}.get(split, "train")
    claims = load_dataset(
        "parquet",
        data_files={
            split_name: f"{_SCIFACT_PARQUET_BASE}/claims/{split_name}/0000.parquet"
        },
        split=split_name,
    )
    corpus = load_dataset(
        "parquet",
        data_files={"train": f"{_SCIFACT_PARQUET_BASE}/corpus/train/0000.parquet"},
        split="train",
    )
    corpus_by_id: dict[str, dict[str, Any]] = {}
    for doc in corpus:
        abstract = doc.get("abstract") or []
        text = " ".join(str(s) for s in abstract) if isinstance(abstract, list) else str(abstract)
        corpus_by_id[str(doc.get("doc_id"))] = {
            "doc_id": str(doc.get("doc_id")),
            "title": str(doc.get("title") or ""),
            "text": text,
        }
    tasks: list[ResearchTask] = []
    for index, record in enumerate(claims):
        if limit is not None and len(tasks) >= limit:
            break
        cited = [str(c) for c in (record.get("cited_doc_ids") or [])]
        evidence_doc = str(record.get("evidence_doc_id") or "")
        docs = list(dict.fromkeys([evidence_doc, *cited]))
        joined = {
            "id": str(record.get("id")),
            "claim": record.get("claim"),
            "docs": [corpus_by_id[d] for d in docs if d in corpus_by_id],
            "evidence": {
                evidence_doc: [{"label": record.get("evidence_label") or "SUPPORT"}]
            }
            if evidence_doc
            else {},
        }
        try:
            tasks.append(_scifact_task(joined, index))
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return tasks


def load_hf_tasks(
    dataset_name: str,
    split: str = "train",
    limit: int | None = None,
    **load_kwargs: Any,
) -> list[ResearchTask]:
    """Load tasks from a HF dataset. Lazily imports `datasets` (optional dep)."""
    if dataset_name not in HF_CONVERTERS:
        raise ValueError(
            f"unsupported HF dataset {dataset_name!r}; supported: {sorted(HF_CONVERTERS)}"
        )
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Hugging Face ingestion requires the optional `datasets` package: "
            "pip install 'kurisu-research[hf]'"
        ) from exc
    if dataset_name == "scifact":
        return _load_scifact_tasks(split, limit, load_dataset)
    repo_id = HF_REPO_IDS.get(dataset_name, dataset_name)
    config_name = load_kwargs.pop("name", None) or HF_DATASET_CONFIGS.get(dataset_name)
    revision = load_kwargs.pop("revision", None) or HF_DATASET_REVISIONS.get(dataset_name)
    if revision:
        load_kwargs["revision"] = revision
    if config_name:
        dataset = load_dataset(repo_id, config_name, split=split, **load_kwargs)
    else:
        dataset = load_dataset(repo_id, split=split, **load_kwargs)
    tasks: list[ResearchTask] = []
    for index, record in enumerate(dataset):
        if limit is not None and len(tasks) >= limit:
            break
        try:
            converted = _convert_hf_record(dataset_name, dict(record), index=index)
        except (ValueError, KeyError, TypeError, AttributeError):
            # Skip individual malformed records instead of losing the
            # whole source; conversion errors are converter-specific.
            continue
        for task in converted:
            if limit is not None and len(tasks) >= limit:
                break
            tasks.append(task)
    return tasks


load_huggingface_tasks = load_hf_tasks
tasks_from_huggingface = load_hf_tasks
