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


def run_grpo_training(
    config: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    sft_adapter: str | Path,
    output_dir: str | Path,
) -> Path:
    """Full GPU GRPO path. Heavy libraries are imported lazily here."""
    from training.grpo_reward import build_grpo_dataset_records, kurisu_combined_reward

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_records = build_grpo_dataset_records(list(records))

    try:
        from unsloth import FastLanguageModel
    except ImportError:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(config["base_model"]))
        model = AutoModelForCausalLM.from_pretrained(str(config["base_model"]))
    else:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(config["base_model"]),
            max_seq_length=int(config["max_prompt_length"])
            + int(config["max_completion_length"]),
            load_in_4bit=True,
            dtype=None,
        )

    from peft import PeftModel

    model = PeftModel.from_pretrained(model, str(sft_adapter))

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    dataset = Dataset.from_list(dataset_records)
    training_args = GRPOConfig(
        output_dir=str(output_dir),
        max_prompt_length=int(config["max_prompt_length"]),
        max_completion_length=int(config["max_completion_length"]),
        num_generations=int(config["num_generations"]),
        learning_rate=float(config["learning_rate"]),
        beta=float(config["beta"]),
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
        max_steps=int(config["max_steps"]),
        temperature=float(config["temperature"]),
        seed=int(config["seed"]),
        logging_steps=10,
        save_strategy="steps",
        save_steps=100,
    )
    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        reward_funcs=[kurisu_combined_reward],
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    adapter_dir = output_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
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
    parser.add_argument("--sft-adapter", default=None)
    parser.add_argument("--output-dir", default="outputs/grpo")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-missing-adapter", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        errors = validate_grpo_config(config)
        if errors:
            raise ValueError("; ".join(errors))
        records = load_grpo_records(args.train_file)
        adapter = args.sft_adapter or config.get("sft_adapter_path")
        if not adapter:
            raise ValueError("no SFT adapter path (config or --sft-adapter)")
        adapter_missing = not Path(str(adapter)).exists()
        if adapter_missing and not (args.dry_run and args.allow_missing_adapter):
            raise FileNotFoundError(f"SFT adapter not found: {adapter}")
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}")
        return 2
    if args.dry_run:
        print(json.dumps({"config": config, "sft_adapter": str(adapter)}, indent=2))
        print(json.dumps({"dataset": dataset_stats(records)}))
        print("reward_functions: [kurisu_combined_reward]")
        return 0
    run_grpo_training(config, records, str(adapter), args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
