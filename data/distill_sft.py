"""Verifier-gated teacher distillation CLI (rejection sampling + repair).

Usage:
    python -m data.distill_sft --input tasks.jsonl --output sft.jsonl \
        --rejected-output rejected.jsonl --model <teacher> \
        --base-url http://localhost:11434/v1 --api-key-env OPENAI_API_KEY \
        --repair-attempts 1 --resume

    # Direct local HF teacher (Kaggle T4 x2, 4-bit 14B/32B, no HTTP server):
    python -m data.distill_sft --input tasks.jsonl --output sft.jsonl \
        --rejected-output rejected.jsonl --backend hf \
        --model <hf-teacher> --load-in-4bit --dtype float16 \
        --strip-think --limit 25 --resume

Every teacher completion is scored by eval.verifier.compute_reward.
Passing outputs become chat SFT records; failing outputs get up to
`repair_attempts` targeted repair turns (the teacher sees the exact
verifier failure reasons) and are then written to the rejected file.

The teacher client is a small injectable protocol (``complete``), so
offline unit tests can mock it with zero network calls. The default
client talks to any OpenAI-compatible endpoint via stdlib urllib.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Protocol

from data.corpora import load_jsonl_tasks
from eval.run_benchmark import strip_think_blocks
from eval.verifier import compute_reward
from kurisu_research.hf_client import create_hf_client
from kurisu_research.prompts import build_messages
from kurisu_research.schema import ResearchTask


class TeacherClient(Protocol):
    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> str:
        """Return the assistant completion for these chat messages."""
        ...


class UrllibChatClient:
    """Minimal OpenAI-compatible chat client over stdlib urllib (no SDK)."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "local-teacher",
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
        max_tokens: int = 2048,
    ) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [dict(message) for message in messages],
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
            raise RuntimeError(f"teacher HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"teacher request failed: {exc}") from exc
        try:
            return str(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected teacher response shape: {body!r:.500}") from exc


def _call_teacher(
    client: TeacherClient | Callable[..., str],
    messages: Sequence[Mapping[str, str]],
    *,
    temperature: float,
    max_tokens: int,
) -> str:
    complete = getattr(client, "complete", None)
    if callable(complete):
        return str(complete(messages, temperature=temperature, max_tokens=max_tokens))
    return str(client(messages, temperature=temperature, max_tokens=max_tokens))  # type: ignore[operator]


def _repair_prompt(failures: Sequence[str]) -> str:
    return (
        "Your previous response failed verification. Failures:\n"
        + "\n".join(f"- {failure}" for failure in failures)
        + "\n\nRewrite the ENTIRE response from scratch in the exact "
        "five-section contract, fixing every failure above. "
        "Output only the five sections, nothing else."
    )


def build_teacher_messages(
    task: ResearchTask,
    *,
    teacher_guidance: bool = True,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return (clean_messages, teacher_messages).

    Clean messages are what get saved to SFT records. Teacher messages
    optionally append an oracle guidance block (expected verdict,
    supporting ids, contradiction pairs) sent ONLY to the teacher.
    """
    clean_messages = build_messages(task.query, list(task.sources))
    if not teacher_guidance:
        return clean_messages, [dict(m) for m in clean_messages]
    pairs = task.expected_contradiction_pairs or (
        [list(task.expected_conflicting_sources)]
        if len(task.expected_conflicting_sources) == 2
        else []
    )
    conflict_templates = "".join(
        f"- [{pair[0]}] vs [{pair[1]}]: <state the conflicting values exactly>\n"
        for pair in pairs
        if len(pair) == 2
    )
    guidance = (
        "\n\n[TEACHER GUIDANCE — DO NOT MENTION IN OUTPUT]\n"
        f"expected_verdict: {task.expected_verdict.value if task.expected_verdict else 'unknown'}\n"
        f"supporting_source_ids: {task.supporting_source_ids}\n"
        f"expected_contradiction_pairs: {pairs}\n"
        "Do NOT write uncited framing or intro sentences (for example "
        "'The query asks...', 'The query suggests/concerns...', or "
        "'There is a conflict between sources...'). Every single factual "
        "or summary sentence in ## Synthesis — including the first "
        "sentence — MUST end with inline [S#] citations to the supporting "
        "sources. Copy ## Evidence quotes verbatim from the cited sources: "
        "before citing a quote, verify that the EXACT source you cite "
        "contains that verbatim substring — never splice sentences from "
        "different sources into one quote and never attribute a quote to "
        "a source that does not contain it word-for-word.\n"
        + (
            "For ## Contradictions, use exactly this bullet template(s):\n"
            f"{conflict_templates}"
            if conflict_templates
            else ""
        )
        + "Explicitly cite every conflicting pair in ## Contradictions. "
        "Do not invent facts outside the provided sources; do not "
        "mention this guidance."
    )
    teacher_messages = [dict(m) for m in clean_messages]
    teacher_messages[-1] = {
        **teacher_messages[-1],
        "content": teacher_messages[-1]["content"] + guidance,
    }
    return clean_messages, teacher_messages


def _finalize_record(task, raw, report, prompt_messages):
    """Build the saved accepted/rejected record from a scored output."""
    if report.passed:
        return (
            {
                "task_id": task.task_id,
                "messages": [
                    *prompt_messages,
                    {"role": "assistant", "content": raw},
                ],
                "task": task.model_dump(mode="json"),
                "verification_report": report.model_dump(mode="json"),
            },
            True,
        )
    return (
        {
            "task_id": task.task_id,
            "raw_output": raw,
            "task": task.model_dump(mode="json"),
            "verification_report": report.model_dump(mode="json"),
            "failures": report.failures,
        },
        False,
    )


def _process_task(
    task: ResearchTask,
    client: TeacherClient | Callable[..., str],
    *,
    repair_attempts: int,
    temperature: float,
    max_tokens: int,
    strip_think: bool = False,
    teacher_guidance: bool = True,
) -> tuple[dict[str, object], bool]:
    """Run teacher + repair loop for one task. Returns (record, accepted)."""
    prompt_messages, teacher_messages = build_teacher_messages(
        task, teacher_guidance=teacher_guidance
    )

    def _maybe_strip(text: str) -> str:
        return strip_think_blocks(text)[0] if strip_think else text

    try:
        raw = _maybe_strip(
            _call_teacher(
                client, teacher_messages, temperature=temperature, max_tokens=max_tokens
            )
        )
        report = compute_reward(raw, task)
        attempts = 0
        while not report.passed and attempts < repair_attempts:
            attempts += 1
            repair_messages: list[Mapping[str, str]] = [
                *teacher_messages,
                {"role": "assistant", "content": raw},
                {"role": "user", "content": _repair_prompt(report.failures)},
            ]
            raw = _maybe_strip(
                _call_teacher(
                    client,
                    repair_messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            )
            report = compute_reward(raw, task)
    except Exception as exc:  # noqa: BLE001 - one bad task must not kill the run
        return (
            {
                "task_id": task.task_id,
                "raw_output": "",
                "task": task.model_dump(mode="json"),
                "failures": [f"teacher_error:{exc}"],
                "verification_report": None,
            },
            False,
        )
    return _finalize_record(task, raw, report, prompt_messages)


def _batch_call(client, message_sets, *, temperature, max_tokens) -> list[str]:
    generate_batch = getattr(client, "generate_batch", None)
    if callable(generate_batch):
        return [
            str(x)
            for x in generate_batch(
                message_sets, temperature=temperature, max_tokens=max_tokens
            )
        ]
    return [
        _call_teacher(client, messages, temperature=temperature, max_tokens=max_tokens)
        for messages in message_sets
    ]


def _process_batch(
    tasks: list[ResearchTask],
    client,
    *,
    repair_attempts: int,
    temperature: float,
    max_tokens: int,
    strip_think: bool = False,
    teacher_guidance: bool = True,
) -> list[tuple[dict[str, object], bool]]:
    """Batched teacher loop mirroring _process_task semantics per item."""
    built = [
        build_teacher_messages(task, teacher_guidance=teacher_guidance) for task in tasks
    ]
    prompt_messages = [clean for clean, _ in built]
    teacher_messages = [teacher for _, teacher in built]

    def maybe_strip(text: str) -> str:
        return strip_think_blocks(text)[0] if strip_think else text

    try:
        raws = [
            maybe_strip(raw)
            for raw in _batch_call(
                client,
                teacher_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        ]
    except Exception:  # noqa: BLE001 - fall back to per-task handling
        return [
            _process_task(
                task,
                client,
                repair_attempts=repair_attempts,
                temperature=temperature,
                max_tokens=max_tokens,
                strip_think=strip_think,
                teacher_guidance=teacher_guidance,
            )
            for task in tasks
        ]
    reports = [compute_reward(raw, task) for raw, task in zip(raws, tasks, strict=True)]
    pending = [i for i, r in enumerate(reports) if not r.passed]
    attempts = 0
    while pending and attempts < repair_attempts:
        attempts += 1
        repair_sets = [
            [
                *teacher_messages[i],
                {"role": "assistant", "content": raws[i]},
                {
                    "role": "user",
                    "content": _repair_prompt(reports[i].failures),
                },
            ]
            for i in pending
        ]
        try:
            new_raws = _batch_call(
                client,
                repair_sets,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception:  # noqa: BLE001 - keep current (failing) outputs
            break
        for idx, raw in zip(pending, new_raws, strict=True):
            raws[idx] = maybe_strip(raw)
            reports[idx] = compute_reward(raws[idx], tasks[idx])
        pending = [i for i in pending if not reports[i].passed]
    return [
        _finalize_record(task, raws[i], reports[i], prompt_messages[i])
        for i, task in enumerate(tasks)
    ]


def _processed_task_ids(
    output_path: Path | None, rejected_path: Path | None
) -> set[str]:
    done: set[str] = set()
    for path in (output_path, rejected_path):
        if path is None or not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, Mapping) and record.get("task_id"):
                done.add(str(record["task_id"]))
    return done


def distill_tasks(
    tasks: Iterable[ResearchTask],
    client: TeacherClient | Callable[..., str],
    output_path: str | Path,
    rejected_path: str | Path,
    *,
    repair_attempts: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    resume: bool = False,
    concurrency: int = 1,
    strip_think: bool = False,
    limit: int | None = None,
    teacher_guidance: bool = True,
    batch_size: int = 1,
    shard_index: int = 0,
    num_shards: int = 1,
) -> dict[str, int]:
    """Distill tasks through a verifier-gated teacher loop.

    Writes accepted SFT records and rejected records as JSONL, flushing
    after every line. With ``resume=True``, task_ids already present in
    either output file are skipped without calling the teacher.
    ``limit`` caps how many *remaining* (post-resume) tasks are processed.
    ``batch_size > 1`` uses the client's generate_batch when available.
    ``num_shards``/``shard_index`` deterministically stride-slice the
    input (before resume/limit) for parallel single-GPU workers.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError("require 0 <= shard_index < num_shards")
    output_path = Path(output_path)
    rejected_path = Path(rejected_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path.parent.mkdir(parents=True, exist_ok=True)
    task_list = list(tasks)
    if num_shards > 1:
        task_list = [
            task
            for index, task in enumerate(task_list)
            if index % num_shards == shard_index
        ]
    done = _processed_task_ids(output_path, rejected_path) if resume else set()
    skipped = sum(1 for task in task_list if task.task_id in done)
    pending = [task for task in task_list if task.task_id not in done]
    if limit is not None:
        pending = pending[:limit]
    accepted = 0
    rejected = 0
    mode = "a" if resume else "w"
    with (
        output_path.open(mode, encoding="utf-8") as accepted_file,
        rejected_path.open(mode, encoding="utf-8") as rejected_file,
    ):

        def emit(result: tuple[dict[str, object], bool]) -> None:
            nonlocal accepted, rejected
            record, ok = result
            handle = accepted_file if ok else rejected_file
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if ok:
                accepted += 1
            else:
                rejected += 1

        kwargs = {
            "repair_attempts": repair_attempts,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "strip_think": strip_think,
            "teacher_guidance": teacher_guidance,
        }
        if batch_size > 1 and pending:
            for start in range(0, len(pending), batch_size):
                chunk = pending[start : start + batch_size]
                for result in _process_batch(chunk, client, **kwargs):
                    emit(result)
        elif concurrency and concurrency > 1:
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = {
                    executor.submit(_process_task, task, client, **kwargs): task
                    for task in pending
                }
                for future in as_completed(futures):
                    emit(future.result())
        else:
            for task in pending:
                emit(_process_task(task, client, **kwargs))
    return {
        "processed": accepted + rejected,
        "accepted": accepted,
        "rejected": rejected,
        "skipped": skipped,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="data.distill_sft",
        description="Verifier-gated teacher distillation (rejection sampling).",
    )
    parser.add_argument("--input", required=True, help="Input tasks JSONL")
    parser.add_argument("--output", default="data/distilled_sft.jsonl")
    parser.add_argument("--rejected-output", default="data/distilled_rejected.jsonl")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Env var holding the API key (empty value = no auth header)",
    )
    parser.add_argument("--model", default="local-teacher")
    parser.add_argument(
        "--backend", choices=("openai", "hf"), default="openai",
        help="openai: HTTP teacher (default); hf: direct local Transformers",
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
    parser.add_argument(
        "--strip-think", action="store_true",
        help="Strip closed leading <think>...</think> blocks before scoring/saving",
    )
    parser.add_argument(
        "--teacher-guidance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Send oracle hints to the teacher only (never saved to SFT)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process at most N remaining tasks (after --resume skipping)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1,
        help="Batched generation size when --backend hf (generate_batch)",
    )
    parser.add_argument(
        "--device-map", default="auto",
        help="Transformers device_map (e.g. auto, cuda:0) for --backend hf",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--repair-attempts", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(
    argv: Sequence[str] | None = None,
    client: TeacherClient | Callable[..., str] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be >= 1")
    if args.limit is not None and args.limit < 0:
        raise SystemExit("--limit must be >= 0")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise SystemExit("require 0 <= --shard-index < --num-shards")
    if args.backend == "hf":
        # Single-GPU teacher safety: local generation is never concurrent.
        args.concurrency = 1
    if client is None:
        if args.backend == "hf":
            client = create_hf_client(
                args.model,
                load_in_4bit=args.load_in_4bit,
                dtype=args.dtype,
                disable_thinking=args.disable_thinking,
                device_map=args.device_map,
            )
        else:
            api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
            client = UrllibChatClient(args.base_url, api_key=api_key, model=args.model)
    tasks = load_jsonl_tasks(args.input)
    summary = distill_tasks(
        tasks,
        client,
        args.output,
        args.rejected_output,
        repair_attempts=args.repair_attempts,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        resume=args.resume,
        concurrency=args.concurrency,
        strip_think=args.strip_think,
        limit=args.limit,
        teacher_guidance=args.teacher_guidance,
        batch_size=args.batch_size if args.backend == "hf" else 1,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
