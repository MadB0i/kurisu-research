"""Benchmark runner: OpenAI-compatible client + deterministic verifier.

Usage:
    python -m eval.run_benchmark --input eval/seed_cases.jsonl \
        --model <model> --base-url http://localhost:11434/v1 \
        --out-dir runs/base --resume --concurrency 4 \
        --temperature 0.0 --max-tokens 1024 --strip-think

    # Direct local HF inference (Kaggle T4/P100, no HTTP server):
    python -m eval.run_benchmark --input eval/gold_cases.jsonl \
        --backend hf --model Qwen/Qwen3.5-4B --adapter-dir outputs/grpo/adapter \
        --load-in-4bit --dtype float16 --out-dir runs/gold-hf --resume

Writes predictions.jsonl, summary.json, and summary.md. Every
prediction is scored with eval.verifier.compute_reward (no judge).
The HTTP client is stdlib urllib and cleanly injectable for tests.
The HF backend lazy-imports torch/transformers/peft/bitsandbytes only
inside create_hf_client, and forces concurrency=1 (single GPU).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Protocol

from eval.parser import parse_output
from eval.verifier import compute_reward, load_tasks
from kurisu_research.prompts import build_messages
from kurisu_research.schema import ResearchTask, Verdict, VerificationReport

SUBSCORES = (
    "format_compliance",
    "citation_validity",
    "quote_grounding",
    "verdict_accuracy",
    "contradiction_recall",
    "claim_citation_coverage",
    "section_consistency",
)


class BenchmarkClient(Protocol):
    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        """Return the assistant completion for these chat messages."""
        ...


class UrllibBenchmarkClient:
    """Minimal OpenAI-compatible chat client over stdlib urllib (no SDK)."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "benchmark-model",
        timeout: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [dict(m) for m in messages],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"model HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"model request failed: {exc}") from exc
        try:
            return str(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected model response shape: {body!r:.500}") from exc


def generation_kwargs(
    temperature: float,
    max_tokens: int,
    pad_token_id: int | None = None,
) -> dict[str, object]:
    """Transformers generate() kwargs for greedy or sampled decoding."""
    kwargs: dict[str, object] = {"max_new_tokens": int(max_tokens)}
    if pad_token_id is not None:
        kwargs["pad_token_id"] = pad_token_id
    if temperature == 0.0:
        kwargs["do_sample"] = False
    else:
        kwargs["do_sample"] = True
        kwargs["temperature"] = float(temperature)
    return kwargs


class HFTransformersClient:
    """Direct local Transformers inference client (lazy heavy imports).

    Construct via create_hf_client() for real models, or inject fake
    tokenizer/model objects in tests (no torch/transformers needed).
    """

    def __init__(
        self,
        model_id: str | None = None,
        adapter_dir: str | None = None,
        *,
        tokenizer=None,
        model=None,
        load_in_4bit: bool = False,
        dtype: str = "float16",
        disable_thinking: bool = True,
        device: str | None = None,
        torch_module=None,
    ) -> None:
        self.model_id = model_id
        self.adapter_dir = adapter_dir
        self.load_in_4bit = load_in_4bit
        self.dtype = dtype
        self.disable_thinking = disable_thinking
        self.device = device
        self._torch = torch_module
        self.last_generation_kwargs: dict[str, object] = {}
        if tokenizer is None or model is None:
            loaded = create_hf_client(
                model_id or "",
                adapter_dir=adapter_dir,
                load_in_4bit=load_in_4bit,
                dtype=dtype,
                disable_thinking=disable_thinking,
                device=device,
            )
            self.tokenizer = loaded.tokenizer
            self.model = loaded.model
            self.device = loaded.device
            self._torch = loaded._torch
            self.model_id = loaded.model_id
        else:
            self.tokenizer = tokenizer
            self.model = model

    def _render_prompt(self, messages: Sequence[Mapping[str, str]]) -> str:
        message_dicts = [dict(m) for m in messages]
        apply_template = getattr(self.tokenizer, "apply_chat_template", None)
        if callable(apply_template):
            if self.disable_thinking:
                try:
                    return str(
                        apply_template(
                            message_dicts,
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=False,
                        )
                    )
                except TypeError:
                    return str(
                        apply_template(
                            message_dicts,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    )
            try:
                return str(
                    apply_template(
                        message_dicts,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=True,
                    )
                )
            except TypeError:
                return str(
                    apply_template(
                        message_dicts,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        return "\n".join(
            f"{m.get('role', '')}: {m.get('content', '')}" for m in message_dicts
        )

    def _no_grad(self):
        if self._torch is not None:
            return self._torch.no_grad()
        try:
            import torch

            return torch.no_grad()
        except ImportError:
            return contextlib.nullcontext()

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        prompt_text = self._render_prompt(messages)
        encoded = self.tokenizer(prompt_text, return_tensors="pt")
        if isinstance(encoded, Mapping):
            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")
        else:
            input_ids = encoded.input_ids
            attention_mask = getattr(encoded, "attention_mask", None)
        shape = getattr(input_ids, "shape", None)
        if shape is not None and len(shape) > 1:
            input_len = int(shape[1])
        else:
            input_len = len(input_ids[0])
        if self.device is not None and hasattr(input_ids, "to"):
            input_ids = input_ids.to(self.device)
            if attention_mask is not None and hasattr(attention_mask, "to"):
                attention_mask = attention_mask.to(self.device)
        pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(self.tokenizer, "eos_token_id", None)
        gen_kwargs = generation_kwargs(temperature, max_tokens, pad_token_id)
        self.last_generation_kwargs = dict(gen_kwargs)
        generate_kwargs: dict[str, object] = {"input_ids": input_ids, **gen_kwargs}
        if attention_mask is not None:
            generate_kwargs["attention_mask"] = attention_mask
        with self._no_grad():
            outputs = self.model.generate(**generate_kwargs)
        new_token_ids = outputs[0][input_len:]
        return str(self.tokenizer.decode(new_token_ids, skip_special_tokens=True))


def create_hf_client(
    model_id: str,
    adapter_dir: str | None = None,
    *,
    load_in_4bit: bool = False,
    dtype: str = "float16",
    disable_thinking: bool = True,
    device: str | None = None,
) -> HFTransformersClient:
    """Load a local HF model (+ optional LoRA adapter). Lazy heavy imports."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved_device = device
    if resolved_device is None:
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype not in dtype_map:
        raise ValueError(f"unsupported dtype {dtype!r}; expected {sorted(dtype_map)}")
    torch_dtype = dtype_map[dtype]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model_kwargs: dict[str, object] = {}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.float16 if torch_dtype == "auto" else torch_dtype
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        model_kwargs["torch_dtype"] = torch_dtype
    if resolved_device == "cuda":
        model_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)
    if resolved_device != "cuda" and hasattr(model, "to"):
        try:
            model.to(resolved_device)
        except Exception:  # noqa: BLE001 - mocked/lazy models may not support .to
            pass
    if hasattr(model, "eval"):
        model.eval()
    if getattr(tokenizer, "pad_token", None) is None:
        eos_token = getattr(tokenizer, "eos_token", None)
        if eos_token is not None:
            try:
                tokenizer.pad_token = eos_token
            except Exception:  # noqa: BLE001 - read-only tokenizer attrs in mocks
                pass
    return HFTransformersClient(
        model_id,
        adapter_dir=adapter_dir,
        tokenizer=tokenizer,
        model=model,
        load_in_4bit=load_in_4bit,
        dtype=dtype,
        disable_thinking=disable_thinking,
        device=resolved_device,
        torch_module=torch,
    )


_THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.IGNORECASE | re.DOTALL)


def strip_think_blocks(text: str) -> tuple[str, int, bool]:
    """Strip leading closed <think> blocks.

    Returns (text, think_chars_removed, unclosed). An unclosed leading
    <think> block is left untouched (never silently dropped).
    """
    remaining = text
    removed = 0
    while True:
        match = _THINK_RE.match(remaining)
        if match:
            removed += len(match.group(0))
            remaining = remaining[match.end() :]
            continue
        stripped = remaining.lstrip()
        unclosed = stripped.lower().startswith("<think>") and "</think>" not in stripped.lower()
        return remaining, removed, unclosed


def _call_client(client, messages, *, temperature, max_tokens) -> str:
    complete = getattr(client, "complete", None)
    if callable(complete):
        return str(complete(messages, temperature=temperature, max_tokens=max_tokens))
    return str(client(messages, temperature=temperature, max_tokens=max_tokens))


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (rank - low) * (ordered[high] - ordered[low])


def _evaluate_task(
    task: ResearchTask,
    client,
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    strip_think: bool,
) -> dict[str, object]:
    messages = build_messages(task.query, list(task.sources))
    started = time.perf_counter()
    error: str | None = None
    raw_output = ""
    try:
        raw_output = _call_client(
            client, messages, temperature=temperature, max_tokens=max_tokens
        )
    except Exception as exc:  # noqa: BLE001 - record and score as failure
        error = str(exc)
    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    if strip_think:
        scored_output, think_chars, think_unclosed = strip_think_blocks(raw_output)
    else:
        _, _, think_unclosed = strip_think_blocks(raw_output)
        scored_output, think_chars = raw_output, 0
    report: VerificationReport = compute_reward(scored_output, task)
    parsed = parse_output(scored_output)
    predicted = parsed.verdict
    return {
        "task_id": task.task_id,
        "expected_verdict": task.expected_verdict.value if task.expected_verdict else None,
        "predicted_verdict": predicted.value if predicted is not None else "INVALID",
        "evidence_count": len(parsed.evidence),
        "has_contradictions": len(parsed.contradictions) > 0,
        "contradictions_count": len(parsed.contradictions),
        "passed": report.passed,
        "reward": report.reward,
        "overall_score": report.overall_score,
        "scores": report.scores,
        "failures": report.failures,
        "latency_ms": latency_ms,
        "error": error,
        "output": scored_output,
        "raw_output": raw_output,
        "metadata": {
            "model": model,
            "strip_think": strip_think,
            "think_chars": think_chars,
            "think_unclosed": think_unclosed,
        },
    }


def summarize_records(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Compute the benchmark summary dict from prediction records."""
    total = len(records)

    def _float(record: Mapping[str, object], key: str) -> float:
        value = record.get(key)
        return float(value) if isinstance(value, int | float) else 0.0

    def _score(record: Mapping[str, object], name: str) -> float:
        scores = record.get("scores")
        if isinstance(scores, Mapping) and isinstance(scores.get(name), int | float):
            return float(scores[name])
        raw = record.get(name)
        return float(raw) if isinstance(raw, int | float) else 0.0

    subscore_means = {
        name: round(sum(_score(r, name) for r in records) / total, 6) if total else 0.0
        for name in SUBSCORES
    }
    latencies = [_float(r, "latency_ms") for r in records]
    confusion: dict[str, dict[str, int]] = {
        verdict.value: {} for verdict in Verdict
    }
    per_verdict_total: Counter[str] = Counter()
    per_verdict_correct: Counter[str] = Counter()
    for record in records:
        expected = str(record.get("expected_verdict") or "UNKNOWN")
        predicted = str(record.get("predicted_verdict") or "INVALID")
        if expected not in confusion:
            confusion[expected] = {}
        confusion[expected][predicted] = confusion[expected].get(predicted, 0) + 1
        per_verdict_total[expected] += 1
        if expected == predicted:
            per_verdict_correct[expected] += 1
    per_verdict = {
        verdict.value: {
            "total": per_verdict_total[verdict.value],
            "accuracy": round(
                per_verdict_correct[verdict.value] / per_verdict_total[verdict.value], 6
            )
            if per_verdict_total[verdict.value]
            else 0.0,
        }
        for verdict in Verdict
    }
    trap_total = per_verdict_total[Verdict.INSUFFICIENT_EVIDENCE.value]
    trap_hits = confusion.get(Verdict.INSUFFICIENT_EVIDENCE.value, {})
    answered_total = per_verdict_total[Verdict.ANSWERED.value]

    def _record_text(record: Mapping[str, object]) -> str:
        for key in ("output", "raw_output", "text"):
            value = record.get(key)
            if isinstance(value, str) and value:
                return value
        return ""

    def _has_contradictions(record: Mapping[str, object]) -> bool:
        explicit = record.get("has_contradictions")
        if isinstance(explicit, bool):
            return explicit
        parsed_field = record.get("parsed")
        if isinstance(parsed_field, Mapping):
            items = parsed_field.get("contradictions")
            if isinstance(items, list):
                return len(items) > 0
        direct = record.get("contradictions")
        if isinstance(direct, list):
            return len(direct) > 0
        text = _record_text(record)
        return bool(text) and len(parse_output(text).contradictions) > 0

    def _evidence_count(record: Mapping[str, object]) -> int:
        explicit = record.get("evidence_count")
        if isinstance(explicit, int | float):
            return int(explicit)
        parsed_field = record.get("parsed")
        if isinstance(parsed_field, Mapping):
            evidence = parsed_field.get("evidence")
            if isinstance(evidence, list):
                return len(evidence)
        text = _record_text(record)
        return len(parse_output(text).evidence) if text else 0

    conflict_label = Verdict.CONFLICTING_SOURCES.value
    conflict_records = [
        r for r in records if str(r.get("expected_verdict") or "") == conflict_label
    ]
    non_conflict_records = [
        r for r in records if str(r.get("expected_verdict") or "") != conflict_label
    ]
    quoted_records = [r for r in records if _evidence_count(r) >= 1]

    def _mean_score(subset: Sequence[Mapping[str, object]], name: str) -> float:
        if not subset:
            return 0.0
        return round(sum(_score(r, name) for r in subset) / len(subset), 6)

    contradiction_recall_on_conflicts = _mean_score(
        conflict_records, "contradiction_recall"
    )
    contradiction_false_positive_rate = (
        round(
            sum(1 for r in non_conflict_records if _has_contradictions(r))
            / len(non_conflict_records),
            6,
        )
        if non_conflict_records
        else 0.0
    )
    quote_grounding_on_quoted = _mean_score(quoted_records, "quote_grounding")
    mean_reward = round(sum(_float(r, "reward") for r in records) / total, 6) if total else 0.0
    pass_rate = (
        round(sum(1 for r in records if r.get("passed") is True) / total, 6) if total else 0.0
    )
    return {
        "total": total,
        "overall_reward": mean_reward,
        "mean_reward": mean_reward,
        "pass_rate": pass_rate,
        "strict_pass_rate": pass_rate,
        "subscore_means": subscore_means,
        "per_verdict": per_verdict,
        "confusion_matrix": confusion,
        "trap_hallucination_rate": round(
            (
                trap_hits.get(Verdict.ANSWERED.value, 0)
                + trap_hits.get(Verdict.PARTIALLY_ANSWERED.value, 0)
            )
            / trap_total,
            6,
        )
        if trap_total
        else 0.0,
        "false_abstention_rate": round(
            confusion.get(Verdict.ANSWERED.value, {}).get(
                Verdict.INSUFFICIENT_EVIDENCE.value, 0
            )
            / answered_total,
            6,
        )
        if answered_total
        else 0.0,
        "fabricated_citation_rate": round(
            sum(1 for r in records if _score(r, "citation_validity") < 1.0) / total, 6
        )
        if total
        else 0.0,
        "unverified_quote_rate": round(
            sum(1 for r in records if _score(r, "quote_grounding") < 1.0) / total, 6
        )
        if total
        else 0.0,
        "contradiction_recall_on_conflicts": contradiction_recall_on_conflicts,
        "conflict_task_count": len(conflict_records),
        "contradiction_false_positive_rate": contradiction_false_positive_rate,
        "non_conflict_task_count": len(non_conflict_records),
        "quote_grounding_on_quoted": quote_grounding_on_quoted,
        "quoted_task_count": len(quoted_records),
        "mean_latency_ms": round(sum(latencies) / total, 3) if total else 0.0,
        "p95_latency_ms": round(_percentile(latencies, 95), 3) if total else 0.0,
        "error_count": sum(1 for r in records if r.get("error")),
    }


def _summary_markdown(summary: Mapping[str, object]) -> str:
    conflict_n = summary.get("conflict_task_count", 0)
    non_conflict_n = summary.get("non_conflict_task_count", 0)
    quoted_n = summary.get("quoted_task_count", 0)
    lines = [
        "# Benchmark summary",
        "",
        f"- **Strict Pass Rate: {float(summary['strict_pass_rate']):.6f}**",
        f"- Total: {summary['total']}",
        f"- Overall reward: {summary['overall_reward']:.6f}",
        f"- Trap hallucination rate: {summary['trap_hallucination_rate']:.6f}",
        f"- False abstention rate: {summary['false_abstention_rate']:.6f}",
        f"- Fabricated citation rate: {summary['fabricated_citation_rate']:.6f}",
        f"- Unverified quote rate: {summary['unverified_quote_rate']:.6f}",
        f"- Contradiction Recall (conflicts, N={conflict_n}): "
        f"{float(summary.get('contradiction_recall_on_conflicts', 0.0)):.6f}",
        f"- Contradiction False-Positive Rate (non-conflicts, N={non_conflict_n}): "
        f"{float(summary.get('contradiction_false_positive_rate', 0.0)):.6f}",
        f"- Quote Grounding (quoted, N={quoted_n}): "
        f"{float(summary.get('quote_grounding_on_quoted', 0.0)):.6f}",
        f"- Mean latency (ms): {summary['mean_latency_ms']:.3f}",
        f"- p95 latency (ms): {summary['p95_latency_ms']:.3f}",
        f"- Errors: {summary['error_count']}",
        "",
        "## Sub-scores",
        "",
        "| Sub-score | Mean |",
        "|---|---|",
    ]
    subscores = summary["subscore_means"]
    assert isinstance(subscores, Mapping)
    for name in SUBSCORES:
        lines.append(f"| {name} | {float(subscores[name]):.6f} |")
    lines += ["", "## Per-verdict accuracy", "", "| Expected | Total | Accuracy |", "|---|---|---|"]
    per_verdict = summary["per_verdict"]
    assert isinstance(per_verdict, Mapping)
    for verdict in Verdict:
        entry = per_verdict[verdict.value]
        assert isinstance(entry, Mapping)
        lines.append(f"| {verdict.value} | {entry['total']} | {float(entry['accuracy']):.6f} |")
    lines += [
        "",
        "## Confusion matrix (expected x predicted)",
        "",
        "| Expected | Predicted | Count |",
        "|---|---|---|",
    ]
    confusion = summary["confusion_matrix"]
    assert isinstance(confusion, Mapping)
    for expected in sorted(confusion):
        row = confusion[expected]
        assert isinstance(row, Mapping)
        for predicted in sorted(row):
            lines.append(f"| {expected} | {predicted} | {row[predicted]} |")
    return "\n".join(lines) + "\n"


def _read_predictions(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    records: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def run_benchmark(
    tasks: Sequence[ResearchTask],
    client,
    out_dir: str | Path,
    *,
    model: str = "",
    resume: bool = False,
    concurrency: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    strip_think: bool = False,
    backend: str = "openai",
    adapter_dir: str | None = None,
) -> dict[str, object]:
    """Evaluate tasks with a chat client; write predictions + summaries."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.jsonl"
    done: dict[str, dict[str, object]] = {}
    if resume:
        done = {
            str(r["task_id"]): r for r in _read_predictions(predictions_path) if r.get("task_id")
        }
    pending = [task for task in tasks if task.task_id not in done]
    kwargs = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "strip_think": strip_think,
    }
    mode = "a" if resume and predictions_path.exists() else "w"
    with predictions_path.open(mode, encoding="utf-8") as handle:

        def emit(record: dict[str, object]) -> None:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()

        if concurrency and concurrency > 1 and pending:
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = {
                    executor.submit(_evaluate_task, task, client, **kwargs): task
                    for task in pending
                }
                for future in as_completed(futures):
                    emit(future.result())
        else:
            for task in pending:
                emit(_evaluate_task(task, client, **kwargs))

    records = _read_predictions(predictions_path)
    summary = summarize_records(records)
    summary["model"] = model
    summary["backend"] = backend
    summary["adapter_dir"] = adapter_dir
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(_summary_markdown(summary), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval.run_benchmark",
        description="Score a model on ResearchTasks with the deterministic verifier.",
    )
    parser.add_argument("--input", required=True, help="ResearchTask JSONL")
    parser.add_argument(
        "--backend", choices=("openai", "hf"), default="openai",
        help="openai: HTTP client (default); hf: direct local Transformers",
    )
    parser.add_argument(
        "--adapter-dir", default=None,
        help="PEFT LoRA adapter dir for --backend hf",
    )
    parser.add_argument(
        "--load-in-4bit", action="store_true",
        help="NF4 4-bit quantization via bitsandbytes (--backend hf)",
    )
    parser.add_argument(
        "--dtype", choices=("auto", "float16", "bfloat16", "float32"),
        default="float16",
    )
    parser.add_argument(
        "--disable-thinking", action=argparse.BooleanOptionalAction, default=True,
        help="Pass enable_thinking=False to chat template (--backend hf)",
    )
    parser.add_argument("--model", default="benchmark-model")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--out-dir", default="benchmark_out")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--strip-think", action="store_true")
    return parser


def main(
    argv: Sequence[str] | None = None,
    client=None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be >= 1")
    if args.backend == "hf":
        # Single-GPU safety: local generation is never concurrent.
        args.concurrency = 1
    if client is None:
        if args.backend == "hf":
            client = create_hf_client(
                args.model,
                adapter_dir=args.adapter_dir,
                load_in_4bit=args.load_in_4bit,
                dtype=args.dtype,
                disable_thinking=args.disable_thinking,
            )
        else:
            api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
            client = UrllibBenchmarkClient(
                args.base_url, api_key=api_key, model=args.model
            )
    tasks = load_tasks(args.input)
    summary = run_benchmark(
        tasks,
        client,
        args.out_dir,
        model=args.model,
        resume=args.resume,
        concurrency=args.concurrency,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        strip_think=args.strip_think,
        backend=args.backend,
        adapter_dir=args.adapter_dir,
    )
    print(json.dumps({k: summary[k] for k in ("total", "overall_reward", "strict_pass_rate")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
