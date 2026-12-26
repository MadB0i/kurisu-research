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

# Regex preventing PEFT/LoRA from attaching to vision encoder submodules on
# natively multimodal checkpoints such as Qwen/Qwen3.5-4B.
DEFAULT_EXCLUDE_MODULES = r".*(visual|vision_tower|vision_model|mm_projector).*"
SUPPORTED_DTYPES = ("auto", "bfloat16", "float16", "float32")


def resolve_adapter_dir(path: str | Path) -> Path:
    """Resolve a PEFT adapter dir whether files sit at root or in ``adapter/``."""
    candidate = Path(path)
    if (candidate / "adapter_config.json").exists():
        return candidate
    nested = candidate / "adapter"
    if (nested / "adapter_config.json").exists():
        return nested
    return candidate


def resolve_precision(
    config: Mapping[str, Any],
    *,
    bf16: bool | None = None,
    load_in_4bit: bool | None = None,
    dtype: str | None = None,
) -> dict[str, Any]:
    """Resolve effective ``(dtype, load_in_4bit, use_bf16, use_fp16)`` settings."""
    effective_4bit = bool(config.get("load_in_4bit", False))
    if load_in_4bit is not None:
        effective_4bit = bool(load_in_4bit)

    effective_dtype = str(dtype or config.get("dtype") or "auto")
    if bf16 is True:
        effective_dtype = "bfloat16"
        if load_in_4bit is None:
            effective_4bit = False
    elif bf16 is False and effective_dtype == "bfloat16":
        effective_dtype = "float16"

    if effective_dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            f"unsupported dtype {effective_dtype!r}; expected {list(SUPPORTED_DTYPES)}"
        )

    use_bf16 = effective_dtype == "bfloat16"
    use_fp16 = effective_dtype == "float16"
    return {
        "dtype": effective_dtype,
        "load_in_4bit": effective_4bit,
        "bf16": use_bf16,
        "fp16": use_fp16,
    }


def build_lora_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    """Build PEFT LoraConfig kwargs scoped to language-model layers only."""
    exclude = config.get("exclude_modules", DEFAULT_EXCLUDE_MODULES)
    kwargs: dict[str, Any] = {
        "r": int(config["lora_r"]),
        "lora_alpha": int(config["lora_alpha"]),
        "lora_dropout": float(config["lora_dropout"]),
        "target_modules": list(config["target_modules"]),
        "task_type": "CAUSAL_LM",
    }
    if exclude:
        kwargs["exclude_modules"] = exclude
    return kwargs


def _make_lora_config(config: Mapping[str, Any]):
    from peft import LoraConfig

    kwargs = build_lora_kwargs(config)
    try:
        return LoraConfig(**kwargs)
    except TypeError:
        # Older PEFT versions without exclude_modules.
        kwargs.pop("exclude_modules", None)
        return LoraConfig(**kwargs)


def build_model_load_kwargs(
    torch_module: Any,
    *,
    dtype: str = "bfloat16",
    load_in_4bit: bool = False,
    device_map: str | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build ``AutoModelForCausalLM.from_pretrained`` kwargs for bf16 or 4-bit."""
    dtype_map = {
        "auto": "auto",
        "bfloat16": torch_module.bfloat16,
        "float16": torch_module.float16,
        "float32": torch_module.float32,
    }
    if dtype not in dtype_map:
        raise ValueError(f"unsupported dtype {dtype!r}; expected {sorted(dtype_map)}")
    torch_dtype = dtype_map[dtype]
    kwargs: dict[str, Any] = {}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        compute_dtype = (
            torch_module.bfloat16 if torch_dtype == "auto" else torch_dtype
        )
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    elif torch_dtype != "auto":
        kwargs["dtype"] = torch_dtype
    if device_map is not None:
        kwargs["device_map"] = device_map
    return kwargs


def load_causal_lm(auto_model_cls: Any, model_id: str, model_kwargs: Mapping[str, Any]):
    """Load a causal LM compatible with transformers 4.x (``torch_dtype``) and 5.x (``dtype``)."""
    kwargs = dict(model_kwargs)
    try:
        return auto_model_cls.from_pretrained(model_id, **kwargs)
    except TypeError as exc:
        if "dtype" in kwargs and "unexpected keyword argument 'dtype'" in str(exc):
            kwargs["torch_dtype"] = kwargs.pop("dtype")
            return auto_model_cls.from_pretrained(model_id, **kwargs)
        raise


def _prepare_model_for_lora(model: Any, *, load_in_4bit: bool) -> Any:
    """Disable KV cache and enable input grads for gradient-checkpointed LoRA."""
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if load_in_4bit:
        try:
            from peft import prepare_model_for_kbit_training

            return prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        except Exception:  # noqa: BLE001 - fall back to enable_input_require_grads
            pass
    enable_grads = getattr(model, "enable_input_require_grads", None)
    if callable(enable_grads):
        enable_grads()
    return model


def _ensure_pad_token(tokenizer: Any) -> None:
    if getattr(tokenizer, "pad_token", None) is None:
        eos_token = getattr(tokenizer, "eos_token", None)
        if eos_token is not None:
            try:
                tokenizer.pad_token = eos_token
            except Exception:  # noqa: BLE001 - read-only tokenizer attrs in mocks
                pass


def build_sft_config_kwargs(
    config: Mapping[str, Any],
    output_dir: str | Path,
    *,
    use_bf16: bool = False,
    use_fp16: bool = False,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Build base TRL ``SFTConfig`` keyword arguments (CPU-testable)."""
    is_smoke = max_steps is not None and int(max_steps) > 0
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": int(config["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(config["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(config["gradient_accumulation_steps"]),
        "learning_rate": float(config["learning_rate"]),
        "num_train_epochs": int(config["num_train_epochs"]),
        "lr_scheduler_type": str(config["lr_scheduler_type"]),
        "logging_steps": 1 if is_smoke else 10,
        "save_strategy": "no" if is_smoke else "epoch",
        "eval_strategy": "no" if is_smoke else "epoch",
        "seed": int(config["seed"]),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "bf16": bool(use_bf16),
        "fp16": bool(use_fp16 and not use_bf16),
    }
    if is_smoke:
        kwargs["max_steps"] = int(max_steps)
    return kwargs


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
    *,
    bf16: bool | None = None,
    load_in_4bit: bool | None = None,
    dtype: str | None = None,
    max_steps: int | None = None,
    adapter_out_dir: str | Path | None = None,
) -> Path:
    """Full GPU training path. Heavy libraries are imported lazily here."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    precision = resolve_precision(
        config, bf16=bf16, load_in_4bit=load_in_4bit, dtype=dtype
    )
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        # Clean fallback: plain Transformers + PEFT when Unsloth is absent.
        return _run_sft_training_transformers(
            config,
            train_records,
            val_records,
            output_dir,
            precision=precision,
            max_steps=max_steps,
            adapter_out_dir=adapter_out_dir,
        )

    import torch

    unsloth_dtype = (
        torch.bfloat16
        if precision["dtype"] == "bfloat16"
        else torch.float16
        if precision["dtype"] == "float16"
        else None
    )
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(config["base_model"]),
        max_seq_length=int(config["max_seq_length"]),
        load_in_4bit=bool(precision["load_in_4bit"]),
        dtype=unsloth_dtype,
    )
    _ensure_pad_token(tokenizer)
    model = _prepare_model_for_lora(model, load_in_4bit=bool(precision["load_in_4bit"]))
    peft_config = _make_lora_config(config)
    model = FastLanguageModel.get_peft_model(model, peft_config=peft_config)

    return _train_with_trl(
        model,
        tokenizer,
        config,
        train_records,
        val_records,
        output_dir,
        use_bf16=bool(precision["bf16"]),
        use_fp16=bool(precision["fp16"]),
        max_steps=max_steps,
        adapter_out_dir=adapter_out_dir,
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


def _construct_sft_config(
    sft_config_cls: Any,
    base_kwargs: Mapping[str, Any],
    *,
    warmup_ratio: float,
    max_seq_length: int,
    responses_only: bool,
):
    """Instantiate TRL ``SFTConfig`` cleanly across TRL/transformers 4.x and 5.x."""
    # transformers v5.2+ deprecated/removed warmup_ratio in favor of float warmup_steps.
    warmup_options = (
        {"warmup_steps": warmup_ratio},
        {"warmup_ratio": warmup_ratio},
    )
    # TRL >=0.20 renamed max_seq_length -> max_length.
    length_options = (
        {"max_length": max_seq_length},
        {"max_seq_length": max_seq_length},
        {},
    )
    # TRL renamed assistant_only_loss -> completion_only_loss across versions.
    masking_options = (
        ({"completion_only_loss": True}, {"assistant_only_loss": True}, {})
        if responses_only
        else ({},)
    )
    eval_keys = ("eval_strategy", "evaluation_strategy")
    last_error: Exception | None = None
    for eval_key in eval_keys:
        for warmup_opt in warmup_options:
            for length_opt in length_options:
                for mask_opt in masking_options:
                    kwargs = dict(base_kwargs)
                    if eval_key != "eval_strategy" and "eval_strategy" in kwargs:
                        kwargs[eval_key] = kwargs.pop("eval_strategy")
                    kwargs.update(warmup_opt)
                    kwargs.update(length_opt)
                    kwargs.update(mask_opt)
                    try:
                        return sft_config_cls(**kwargs)
                    except TypeError as exc:
                        last_error = exc
                        continue
    raise RuntimeError(f"could not construct SFTConfig with supported kwargs: {last_error}")


def _train_with_trl(
    model,
    tokenizer,
    config,
    train_records,
    val_records,
    output_dir,
    *,
    use_bf16: bool = False,
    use_fp16: bool = False,
    max_steps: int | None = None,
    adapter_out_dir: str | Path | None = None,
):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    train_dataset = Dataset.from_list(_render_prompt_completion(train_records, tokenizer))
    eval_dataset = Dataset.from_list(_render_prompt_completion(val_records, tokenizer))
    base_kwargs = build_sft_config_kwargs(
        config,
        output_dir,
        use_bf16=use_bf16,
        use_fp16=use_fp16,
        max_steps=max_steps,
    )
    training_args = _construct_sft_config(
        SFTConfig,
        base_kwargs,
        warmup_ratio=float(config["warmup_ratio"]),
        max_seq_length=int(config["max_seq_length"]),
        responses_only=bool(config.get("train_on_responses_only", False)),
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    adapter_dir = Path(adapter_out_dir) if adapter_out_dir else Path(output_dir) / "adapter"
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


def _run_sft_training_transformers(
    config,
    train_records,
    val_records,
    output_dir,
    *,
    precision: Mapping[str, Any] | None = None,
    max_steps: int | None = None,
    adapter_out_dir: str | Path | None = None,
):
    import torch
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved = (
        dict(precision)
        if precision is not None
        else resolve_precision(config)
    )
    model_id = str(config["base_model"])
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    _ensure_pad_token(tokenizer)
    device_map = {"": 0} if torch.cuda.is_available() else None
    model_kwargs = build_model_load_kwargs(
        torch,
        dtype=str(resolved["dtype"]),
        load_in_4bit=bool(resolved["load_in_4bit"]),
        device_map=device_map,
    )
    model = load_causal_lm(AutoModelForCausalLM, model_id, model_kwargs)
    model = _prepare_model_for_lora(model, load_in_4bit=bool(resolved["load_in_4bit"]))
    peft_config = _make_lora_config(config)
    model = get_peft_model(model, peft_config)
    # SFTTrainer masking path is shared with the Unsloth branch.
    return _train_with_trl(
        model,
        tokenizer,
        config,
        train_records,
        val_records,
        output_dir,
        use_bf16=bool(resolved["bf16"] and torch.cuda.is_available()),
        use_fp16=bool(resolved["fp16"] and torch.cuda.is_available()),
        max_steps=max_steps,
        adapter_out_dir=adapter_out_dir,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="training.train_sft", description="Stage-1 SFT (QLoRA / bf16) training."
    )
    parser.add_argument("--config", default="configs/train_sft.yaml")
    parser.add_argument("--train-file", default="data/splits/train_sft.jsonl")
    parser.add_argument("--val-file", default="data/splits/val_sft.jsonl")
    parser.add_argument("--output-dir", default="outputs/sft")
    parser.add_argument(
        "--adapter-dir",
        default=None,
        help="Optional explicit directory to save the final LoRA adapter "
        "(defaults to <output-dir>/adapter).",
    )
    parser.add_argument(
        "--dtype",
        choices=SUPPORTED_DTYPES,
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
        help="Override config load_in_4bit setting.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional step cap (e.g. 5 for a smoke test).",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        errors = validate_sft_config(config)
        if errors:
            raise ValueError("; ".join(errors))
        precision = resolve_precision(
            config,
            bf16=args.bf16,
            load_in_4bit=args.load_in_4bit,
            dtype=args.dtype,
        )
        train_records = load_sft_records(args.train_file)
        val_records = load_sft_records(args.val_file)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}")
        return 2
    if args.dry_run:
        print(
            json.dumps(
                {
                    "config": config,
                    "precision": precision,
                    "max_steps": args.max_steps,
                    "lora": build_lora_kwargs(config),
                },
                indent=2,
                default=str,
            )
        )
        print(json.dumps({
            "train": dataset_stats(train_records),
            "val": dataset_stats(val_records),
        }))
        print("--- sample formatted record ---")
        print(format_sample(train_records[0])[:2000])
        return 0
    run_sft_training(
        config,
        train_records,
        val_records,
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
