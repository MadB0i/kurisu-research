"""Tokenizer config sanitizer (pure Python, no ML imports).

Known HF/Unsloth export pitfall: `extra_special_tokens` in
tokenizer_config.json can be a list of token strings instead of a
mapping, which breaks downstream GGUF/Ollama loaders. This utility
converts list-valued entries to mapping form without losing tokens,
cleans other common malformed fields, and writes the file back only
when something actually changed (idempotent).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _clean_extra_special_tokens(value: Any) -> Any:
    if isinstance(value, list):
        cleaned: dict[str, Any] = {}
        for item in value:
            if isinstance(item, str):
                cleaned[item] = item
            elif isinstance(item, Mapping) and item.get("token") is not None:
                token = str(item["token"])
                cleaned[token] = {str(k): v for k, v in item.items()}
            elif isinstance(item, Mapping):
                for key, token in item.items():
                    cleaned[str(key)] = str(token)
        return cleaned
    if isinstance(value, Mapping):
        cleaned_map: dict[str, Any] = {}
        for key, token in value.items():
            if token is None:
                continue
            if isinstance(token, list):
                if token:
                    cleaned_map[str(key)] = token[0]
                continue
            cleaned_map[str(key)] = token
        return cleaned_map
    return {}


def _clean_added_tokens_decoder(value: Any) -> Any:
    if not isinstance(value, Mapping):
        return {}
    cleaned: dict[str, Any] = {}
    for key, entry in value.items():
        if isinstance(entry, Mapping):
            cleaned_entry = dict(entry)
            if "content" in cleaned_entry:
                cleaned_entry["content"] = str(cleaned_entry["content"])
            cleaned[str(key)] = cleaned_entry
        elif isinstance(entry, str):
            cleaned[str(key)] = {"content": entry}
        elif isinstance(entry, list) and entry:
            first = entry[0]
            if isinstance(first, Mapping):
                cleaned[str(key)] = dict(first)
            else:
                cleaned[str(key)] = {"content": str(first)}
    return cleaned


def clean_tokenizer_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return a sanitized deep copy of a tokenizer_config mapping."""
    cleaned = copy.deepcopy(dict(config))
    if "extra_special_tokens" in cleaned:
        cleaned["extra_special_tokens"] = _clean_extra_special_tokens(
            cleaned["extra_special_tokens"]
        )
    if "added_tokens_decoder" in cleaned:
        cleaned["added_tokens_decoder"] = _clean_added_tokens_decoder(
            cleaned["added_tokens_decoder"]
        )
    for key, value in list(cleaned.items()):
        if value is None and key in {
            "unk_token", "bos_token", "eos_token", "pad_token", "sep_token", "cls_token"
        }:
            del cleaned[key]
        elif isinstance(value, str) and (
            key.endswith("_token") or key == "tokenizer_class"
        ):
            cleaned[key] = value.strip()
    return cleaned


def sanitize_tokenizer_config(model_dir: Path | str) -> bool:
    """Sanitize ``<model_dir>/tokenizer_config.json`` in place.

    Returns True if the file was modified. Missing files are a no-op
    (False); malformed JSON raises ValueError rather than guessing.
    """
    path = Path(model_dir) / "tokenizer_config.json"
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed tokenizer_config.json at {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"tokenizer_config.json is not a JSON object: {path}")
    cleaned = clean_tokenizer_config(data)
    if cleaned == data:
        return False
    path.write_text(
        json.dumps(cleaned, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return True
