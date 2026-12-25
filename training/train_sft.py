"""Stage-1 SFT training CLI (QLoRA). GPU libraries are lazy-imported.

    python -m training.train_sft --config configs/train_sft.yaml \
        --train-file data/splits/train_sft.jsonl \
        --val-file data/splits/val_sft.jsonl \
        --output-dir outputs/sft [--dry-run]

--dry-run validates config + JSONL schema and prints stats/sample
prompt without importing torch/unsloth/transformers/peft/trl.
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
    "max_seq_length",
    "load_in_4bit",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "target_modules",
    "learning_rate",
    "lr_scheduler_type",
    "warmup_ratio",
    "num_train_epochs",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "seed",
    "train_on_responses_only",
)


def load_config(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"config is not a mapping: {path}")
    return data


def validate_sft_config(config: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in _REQUIRED:
        if key not in config:
            errors.append(f"missing config key: {key}")
    if errors:
        return errors
    if int(config["max_seq_length"]) <= 0:
        errors.append("max_seq_length must be positive")
    if int(config["lora_r"]) <= 0 or int(config["lora_alpha"]) <= 0:
        errors.append("lora_r and lora_alpha must be positive")
    if not (0.0 <= float(config["lora_dropout"]) < 1.0):
        errors.append("lora_dropout must be in [0, 1)")
    if not config["target_modules"]:
        errors.append("target_modules must be non-empty")
    if float(config["learning_rate"]) <= 0:
        errors.append("learning_rate must be positive")
    if not (0.0 <= float(config["warmup_ratio"]) <= 1.0):
        errors.append("warmup_ratio must be in [0, 1]")
    if int(config["num_train_epochs"]) <= 0:
        errors.append("num_train_epochs must be positive")
    if int(config["per_device_train_batch_size"]) <= 0:
        errors.append("per_device_train_batch_size must be positive")
    if int(config["gradient_accumulation_steps"]) <= 0:
        errors.append("gradient_accumulation_steps must be positive")
    return errors


def load_sft_records(path: str | Path) -> list[dict[str, Any]]:
    """Load and schema-check chat SFT JSONL (system/user/assistant roles)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"SFT file not found: {path}")
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record.get("messages") if isinstance(record, Mapping) else None
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{path}:{line_no}: missing messages list")
        roles = [
            m.get("role") for m in messages if isinstance(m, Mapping)
        ]
        if "assistant" not in roles:
            raise ValueError(f"{path}:{line_no}: no assistant message")
        if any(not isinstance(m, Mapping) or not m.get("content") for m in messages):
            raise ValueError(f"{path}:{line_no}: message without content")
        records.append(dict(record))
    if not records:
        raise ValueError(f"SFT file is empty: {path}")
    return records


def dataset_stats(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    chars = 0
    messages = 0
    for record in records:
        for message in record.get("messages", []):
            if isinstance(message, Mapping):
                messages += 1
                chars += len(str(message.get("content", "")))
    return {"records": len(records), "messages": messages, "chars": chars}


def format_sample(record: Mapping[str, Any], enable_thinking: bool = False) -> str:
    """Render one chat record as plain text (dry-run preview)."""
    lines: list[str] = []
    for message in record.get("messages", []):
        if isinstance(message, Mapping):
            lines.append(f"[{message.get('role', '?')}] {message.get('content', '')}")
    text = "\n\n".join(lines)
    if not enable_thinking:
        text = text.replace("<think>\n\n</think>", "").replace("<think></think>", "")
    return text


def normalize_extra_special_tokens(value: Any) -> dict[str, Any]:
    """Coerce tokenizer extra_special_tokens to a plain dict for safe saving.

    Some tokenizers expose a list of tokens; downstream GGUF/Ollama
    loaders expect a mapping, so list entries become identity keys.
    """
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, list):
        return {str(item): str(item) for item in value}
    return {}


def _apply_chat_template(tokenizer: Any, messages: Sequence[Mapping[str, Any]]) -> str:
    try:
        return str(
            tokenizer.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=False,
                enable_thinking=False,
            )
        )
    except TypeError:
        text = str(
            tokenizer.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=False
            )
        )
        return text.replace("<think>\n\n</think>", "").replace("<think></think>", "")


def run_sft_training(
    config: Mapping[str, Any],
    train_records: Sequence[Mapping[str, Any]],
    val_records: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
) -> Path:
    """Full GPU training path. Heavy libraries are imported lazily here."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        # Clean fallback: plain Transformers + PEFT when Unsloth is absent.
        return _run_sft_training_transformers(
            config, train_records, val_records, output_dir
        )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(config["base_model"]),
        max_seq_length=int(config["max_seq_length"]),
        load_in_4bit=bool(config["load_in_4bit"]),
        dtype=None,
    )
    from peft import LoraConfig

    peft_config = LoraConfig(
        r=int(config["lora_r"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        target_modules=list(config["target_modules"]),
        task_type="CAUSAL_LM",
    )
    model = FastLanguageModel.get_peft_model(model, peft_config=peft_config)

    return _train_with_trl(
        model, tokenizer, config, train_records, val_records, output_dir
    )


def _render_prompt_completion(records, tokenizer):
    """Render records as prompt/completion pairs for response-only loss.

    Prompt = system+user turns (with generation prompt), completion =
    the remaining assistant turn text. TRL masks prompt tokens when
    completion/assistant-only loss is enabled.
    """

    def _prompt_text(messages):
        try:
            return str(
                tokenizer.apply_chat_template(
                    list(messages),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            text = str(
                tokenizer.apply_chat_template(
                    list(messages),
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            return text.replace("<think>\n\n</think>", "").replace("<think></think>", "")

    rendered = []
    for record in records:
        messages = list(record["messages"])
        prompt = _prompt_text(messages[:-1])
        full = _apply_chat_template(tokenizer, messages)
        if full.startswith(prompt):
            completion = full[len(prompt) :]
        else:
            completion = _apply_chat_template(tokenizer, messages[-1:])
        rendered.append({"prompt": prompt, "completion": completion})
    return rendered


def _train_with_trl(model, tokenizer, config, train_records, val_records, output_dir):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    train_dataset = Dataset.from_list(_render_prompt_completion(train_records, tokenizer))
    eval_dataset = Dataset.from_list(_render_prompt_completion(val_records, tokenizer))
    base_kwargs = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": int(config["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(config["gradient_accumulation_steps"]),
        "learning_rate": float(config["learning_rate"]),
        "num_train_epochs": int(config["num_train_epochs"]),
        "warmup_ratio": float(config["warmup_ratio"]),
        "lr_scheduler_type": str(config["lr_scheduler_type"]),
        "logging_steps": 10,
        "save_strategy": "epoch",
        "seed": int(config["seed"]),
        "gradient_checkpointing": True,
    }
    responses_only = bool(config.get("train_on_responses_only", False))
    training_args = None
    # TRL renamed assistant_only_loss -> completion_only_loss across
    # versions; try the prompt/completion masking kwarg first.
    masking_keys = ("completion_only_loss", "assistant_only_loss", None)
    for key in masking_keys:
        kwargs = dict(base_kwargs)
        if key is not None and responses_only:
            kwargs[key] = True
        try:
            training_args = SFTConfig(**kwargs)
            break
        except TypeError:
            continue
    if training_args is None:  # pragma: no cover - defensive
        raise RuntimeError("could not construct SFTConfig with supported kwargs")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    adapter_dir = output_dir / "adapter"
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


def _run_sft_training_transformers(config, train_records, val_records, output_dir):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = str(config["base_model"])
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    peft_config = LoraConfig(
        r=int(config["lora_r"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        target_modules=list(config["target_modules"]),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    # SFTTrainer masking path is shared with the Unsloth branch.
    return _train_with_trl(model, tokenizer, config, train_records, val_records, output_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="training.train_sft", description="Stage-1 SFT (QLoRA) training."
    )
    parser.add_argument("--config", default="configs/train_sft.yaml")
    parser.add_argument("--train-file", default="data/splits/train_sft.jsonl")
    parser.add_argument("--val-file", default="data/splits/val_sft.jsonl")
    parser.add_argument("--output-dir", default="outputs/sft")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        errors = validate_sft_config(config)
        if errors:
            raise ValueError("; ".join(errors))
        train_records = load_sft_records(args.train_file)
        val_records = load_sft_records(args.val_file)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}")
        return 2
    if args.dry_run:
        print(json.dumps({"config": config}, indent=2, default=str))
        print(json.dumps({
            "train": dataset_stats(train_records),
            "val": dataset_stats(val_records),
        }))
        print("--- sample formatted record ---")
        print(format_sample(train_records[0])[:2000])
        return 0
    run_sft_training(config, train_records, val_records, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
