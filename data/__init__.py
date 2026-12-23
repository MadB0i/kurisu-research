"""Dataset pipeline: corpora ingestion, traps, distillation, splits, audit."""

from data.corpora import document_hash, load_jsonl_tasks, normalize_whitespace, query_hash

__all__ = ["document_hash", "load_jsonl_tasks", "normalize_whitespace", "query_hash"]
