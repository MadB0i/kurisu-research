"""Stage-2 GRPO/RLVR training CLI. GPU libraries are lazy-imported.

    python -m training.train_grpo --config configs/train_grpo.yaml \
        --train-file data/splits/train_grpo.jsonl \
        --sft-adapter outputs/sft/adapter \
        --output-dir outputs/grpo [--dry-run] [--allow-missing-adapter]

--dry-run validates config + dataset rows and prints resolved settings
without importing torch/unsloth/trl/transformers/peft.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

_REQUIRED = (
    "base_model",
    "max_prompt_length",
    "max_completion_length",
    "num_generations",
    "learning_rate",
    "beta",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "max_steps",
    "temperature",
    "seed",
)


def load_config(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"config is not a mapping: {path}")
    return data


def validate_grpo_config(config: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in _REQUIRED:
        if key not in config:
            errors.append(f"missing config key: {key}")
    if errors:
        return errors
    if int(config["max_prompt_length"]) <= 0 or int(config["max_completion_length"]) <= 0:
        errors.append("max_prompt_length/max_completion_length must be positive")
    if int(config["num_generations"]) < 2:
        errors.append("num_generations must be >= 2")
    if float(config["learning_rate"]) <= 0:
        errors.append("learning_rate must be positive")
    if float(config["beta"]) < 0:
        errors.append("beta must be >= 0")
    if int(config["per_device_train_batch_size"]) <= 0:
        errors.append("per_device_train_batch_size must be positive")
    if int(config["gradient_accumulation_steps"]) <= 0:
        errors.append("gradient_accumulation_steps must be positive")
    if int(config["max_steps"]) <= 0:
        errors.append("max_steps must be positive")
    if float(config["temperature"]) <= 0:
        errors.append("temperature must be positive")
    return errors


def load_grpo_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GRPO file not found: {path}")
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, Mapping) or not record.get("task"):
            raise ValueError(f"{path}:{line_no}: missing task ground truth")
        messages = record.get("messages") or record.get("prompt")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{path}:{line_no}: missing prompt messages")
        records.append(dict(record))
    if not records:
        raise ValueError(f"GRPO file is empty: {path}")
    return records


def dataset_stats(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    verdicts: dict[str, int] = {}
    for record in records:
        task = record.get("task")
        verdict = ""
        if isinstance(task, Mapping):
            verdict = str(task.get("expected_verdict") or "")
        if verdict:
            verdicts[verdict] = verdicts.get(verdict, 0) + 1
    return {"records": len(records), "by_verdict": verdicts}  # type: ignore[dict-item]


def build_grpo_config_kwargs(
    config: Mapping[str, Any],
    output_dir: str | Path,
    *,
    use_bf16: bool = False,
    use_fp16: bool = False,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Build TRL ``GRPOConfig`` keyword arguments (CPU-testable)."""
    resolved_steps = int(max_steps) if max_steps is not None else int(config["max_steps"])
    is_smoke = resolved_steps <= 10
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "max_prompt_length": int(config["max_prompt_length"]),
        "max_completion_length": int(config["max_completion_length"]),
        "num_generations": int(config["num_generations"]),
        "learning_rate": float(config["learning_rate"]),
        "beta": float(config["beta"]),
        "per_device_train_batch_size": int(config["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(config["gradient_accumulation_steps"]),
        "max_steps": resolved_steps,
        "temperature": float(config["temperature"]),
        "seed": int(config["seed"]),
        "logging_steps": 1 if is_smoke else 10,
        "save_strategy": "no" if is_smoke else "steps",
        "save_steps": 100,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "bf16": bool(use_bf16),
        "fp16": bool(use_fp16 and not use_bf16),
    }
    return kwargs


def _construct_grpo_config(
    grpo_config_cls: Any,
    base_kwargs: Mapping[str, Any],
    *,
    enable_thinking: bool,
):
    """Instantiate TRL ``GRPOConfig`` with ``chat_template_kwargs`` fallback."""
    options = (
        {"chat_template_kwargs": {"enable_thinking": bool(enable_thinking)}},
        {},
    )
    last_error: Exception | None = None
    for opt in options:
        kwargs = dict(base_kwargs)
        kwargs.update(opt)
        try:
            return grpo_config_cls(**kwargs)
        except TypeError as exc:
            last_error = exc
            continue
    raise RuntimeError(f"could not construct GRPOConfig with supported kwargs: {last_error}")


def run_grpo_training(
    config: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    sft_adapter: str | Path,
    output_dir: str | Path,
    *,
    bf16: bool | None = None,
    load_in_4bit: bool | None = None,
    dtype: str | None = None,
    max_steps: int | None = None,
    adapter_out_dir: str | Path | None = None,
) -> Path:
    """Full GPU GRPO path. Heavy libraries are imported lazily here."""
    from training.grpo_reward import build_grpo_dataset_records, kurisu_combined_reward
    from training.train_sft import (
        _ensure_pad_token,
        _prepare_model_for_lora,
        build_model_load_kwargs,
        load_causal_lm,
        normalize_extra_special_tokens,
        resolve_adapter_dir,
        resolve_precision,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_adapter = resolve_adapter_dir(sft_adapter)
    precision = resolve_precision(
        config, bf16=bf16, load_in_4bit=load_in_4bit, dtype=dtype
    )
    dataset_records = build_grpo_dataset_records(list(records))

    import torch

    try:
        from unsloth import FastLanguageModel
    except ImportError:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(config["base_model"]))
        device_map = {"": 0} if torch.cuda.is_available() else None
        model_kwargs = build_model_load_kwargs(
            torch,
            dtype=str(precision["dtype"]),
            load_in_4bit=bool(precision["load_in_4bit"]),
            device_map=device_map,
        )
        model = load_causal_lm(
            AutoModelForCausalLM, str(config["base_model"]), model_kwargs
        )
    else:
        unsloth_dtype = (
            torch.bfloat16
            if precision["dtype"] == "bfloat16"
            else torch.float16
            if precision["dtype"] == "float16"
            else None
        )
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(config["base_model"]),
            max_seq_length=int(config["max_prompt_length"])
            + int(config["max_completion_length"]),
            load_in_4bit=bool(precision["load_in_4bit"]),
            dtype=unsloth_dtype,
        )

    _ensure_pad_token(tokenizer)
    try:
        tokenizer.padding_side = "left"
    except Exception:  # noqa: BLE001 - read-only tokenizer attrs in mocks
        pass
    model = _prepare_model_for_lora(model, load_in_4bit=bool(precision["load_in_4bit"]))

    from peft import PeftModel

    # Critical: is_trainable=True so the SFT LoRA adapter actually updates during GRPO.
    model = PeftModel.from_pretrained(
        model, str(resolved_adapter), is_trainable=True
    )

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    dataset = Dataset.from_list(dataset_records)
    base_kwargs = build_grpo_config_kwargs(
        config,
        output_dir,
        use_bf16=bool(precision["bf16"] and torch.cuda.is_available()),
        use_fp16=bool(precision["fp16"] and torch.cuda.is_available()),
        max_steps=max_steps,
    )
    training_args = _construct_grpo_config(
        GRPOConfig,
        base_kwargs,
        enable_thinking=bool(config.get("enable_thinking", False)),
    )
    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        reward_funcs=[kurisu_combined_reward],
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    adapter_dir = Path(adapter_out_dir) if adapter_out_dir else output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    try:
        tokenizer.extra_special_tokens = normalize_extra_special_tokens(
            getattr(tokenizer, "extra_special_tokens", {})
        )
    except Exception:  # noqa: BLE001, S110 - tokenizer variants differ
        pass
    tokenizer.save_pretrained(str(adapter_dir))
    from training.sanitize import sanitize_tokenizer_config

    sanitize_tokenizer_config(adapter_dir)
    return adapter_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="training.train_grpo", description="Stage-2 GRPO/RLVR training."
    )
    parser.add_argument("--config", default="configs/train_grpo.yaml")
    parser.add_argument("--train-file", default="data/splits/train_grpo.jsonl")
    parser.add_argument(
        "--sft-adapter",
        "--adapter-path",
        dest="sft_adapter",
        default=None,
        help="Path to the Stage-1 SFT LoRA adapter (accepts --sft-adapter or --adapter-path).",
    )
    parser.add_argument("--output-dir", default="outputs/grpo")
    parser.add_argument(
        "--adapter-dir",
        default=None,
        help="Optional explicit directory to save the final GRPO LoRA adapter "
        "(defaults to <output-dir>/adapter).",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default=None,
        help="Override model dtype (auto, bfloat16, float16, float32).",
    )
    parser.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train in native bfloat16 (implies --no-load-in-4bit unless specified).",
    )
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override load_in_4bit setting.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional step cap (overrides config max_steps).",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-missing-adapter", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from training.train_sft import resolve_adapter_dir, resolve_precision

    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        errors = validate_grpo_config(config)
        if errors:
            raise ValueError("; ".join(errors))
        precision = resolve_precision(
            config,
            bf16=args.bf16,
            load_in_4bit=args.load_in_4bit,
            dtype=args.dtype,
        )
        records = load_grpo_records(args.train_file)
        raw_adapter = args.sft_adapter or config.get("sft_adapter_path")
        if not raw_adapter:
            raise ValueError("no SFT adapter path (config or --adapter-path/--sft-adapter)")
        adapter = resolve_adapter_dir(str(raw_adapter))
        adapter_missing = not adapter.exists()
        if adapter_missing and not (args.dry_run and args.allow_missing_adapter):
            raise FileNotFoundError(f"SFT adapter not found: {raw_adapter}")
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}")
        return 2
    if args.dry_run:
        print(
            json.dumps(
                {
                    "config": config,
                    "sft_adapter": str(adapter),
                    "precision": precision,
                    "max_steps": args.max_steps,
                },
                indent=2,
            )
        )
        print(json.dumps({"dataset": dataset_stats(records)}))
        print("reward_functions: [kurisu_combined_reward]")
        return 0
    run_grpo_training(
        config,
        records,
        str(adapter),
        args.output_dir,
        bf16=args.bf16,
        load_in_4bit=args.load_in_4bit,
        dtype=args.dtype,
        max_steps=args.max_steps,
        adapter_out_dir=args.adapter_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
