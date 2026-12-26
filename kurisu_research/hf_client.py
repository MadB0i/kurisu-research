"""Shared direct Hugging Face Transformers client (lazy heavy imports).

Used by eval.run_benchmark (--backend hf) and data.distill_sft
(--backend hf) so local 4B-32B teacher/student inference on Kaggle
GPUs needs no HTTP server. torch/transformers/peft/bitsandbytes are
imported only inside create_hf_client (and the no-grad fallback), so
importing this module stays CPU-light.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence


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
        device_map: str | None = None,
        torch_module=None,
    ) -> None:
        self.model_id = model_id
        self.adapter_dir = adapter_dir
        self.load_in_4bit = load_in_4bit
        self.dtype = dtype
        self.disable_thinking = disable_thinking
        self.device = device
        self.device_map = device_map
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
                device_map=device_map,
            )
            self.tokenizer = loaded.tokenizer
            self.model = loaded.model
            self.device = loaded.device
            self.device_map = loaded.device_map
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

    def generate_batch(
        self,
        messages_list: Sequence[Sequence[Mapping[str, str]]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> list[str]:
        """Batched generation with left padding (one generate() per batch).

        Decodes only newly generated tokens per row and clears the CUDA
        cache after every batch so single-GPU VRAM stays bounded.
        """
        if not messages_list:
            return []
        try:
            self.tokenizer.padding_side = "left"
        except Exception:  # noqa: BLE001 - read-only tokenizer attrs in mocks
            pass
        pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(self.tokenizer, "eos_token_id", None)
            try:
                self.tokenizer.pad_token_id = pad_token_id
            except Exception:  # noqa: BLE001
                pass
        prompts = [self._render_prompt(messages) for messages in messages_list]
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True)
        if isinstance(encoded, Mapping):
            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")
        else:
            input_ids = encoded.input_ids
            attention_mask = getattr(encoded, "attention_mask", None)
        shape = getattr(input_ids, "shape", None)
        input_len = int(shape[1]) if shape is not None and len(shape) > 1 else len(input_ids[0])
        if self.device is not None and hasattr(input_ids, "to"):
            input_ids = input_ids.to(self.device)
            if attention_mask is not None and hasattr(attention_mask, "to"):
                attention_mask = attention_mask.to(self.device)
        gen_kwargs = generation_kwargs(temperature, max_tokens, pad_token_id)
        self.last_generation_kwargs = dict(gen_kwargs)
        generate_kwargs: dict[str, object] = {"input_ids": input_ids, **gen_kwargs}
        if attention_mask is not None:
            generate_kwargs["attention_mask"] = attention_mask
        try:
            with self._no_grad():
                outputs = self.model.generate(**generate_kwargs)
        finally:
            cuda = getattr(self._torch, "cuda", None) if self._torch is not None else None
            empty_cache = getattr(cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
        return [
            str(self.tokenizer.decode(row[input_len:], skip_special_tokens=True))
            for row in outputs
        ]


def create_hf_client(
    model_id: str,
    adapter_dir: str | None = None,
    *,
    load_in_4bit: bool = False,
    dtype: str = "float16",
    disable_thinking: bool = True,
    device: str | None = None,
    device_map: str | None = None,
) -> HFTransformersClient:
    """Load a local HF model (+ optional LoRA adapter). Lazy heavy imports.

    device_map="auto" shards one model across visible GPUs; pinning
    device_map="cuda:0" plus CUDA_VISIBLE_DEVICES per worker gives
    zero cross-GPU PCIe overhead on multi-GPU Kaggle instances.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved_device = device
    if resolved_device is None:
        if device_map and device_map != "auto":
            resolved_device = device_map
        else:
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
    elif torch_dtype != "auto":
        model_kwargs["dtype"] = torch_dtype
    if device_map is not None:
        model_kwargs["device_map"] = device_map
    elif resolved_device == "cuda" or resolved_device.startswith("cuda"):
        model_kwargs["device_map"] = "auto"
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    except TypeError as exc:
        if "dtype" in model_kwargs and "unexpected keyword argument 'dtype'" in str(exc):
            model_kwargs["torch_dtype"] = model_kwargs.pop("dtype")
            model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        else:
            raise
    if adapter_dir:
        from pathlib import Path

        from peft import PeftModel

        resolved_adapter = str(adapter_dir)
        candidate = Path(adapter_dir)
        if (
            candidate.is_dir()
            and not (candidate / "adapter_config.json").exists()
            and (candidate / "adapter" / "adapter_config.json").exists()
        ):
            resolved_adapter = str(candidate / "adapter")
        model = PeftModel.from_pretrained(model, resolved_adapter)
    if resolved_device == "cpu" and hasattr(model, "to"):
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
        device_map=device_map,
        torch_module=torch,
    )
