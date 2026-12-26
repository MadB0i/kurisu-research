"""Offline unit tests for scripts/modal_pipeline.py and bf16/LoRA fixes."""

from __future__ import annotations

import ast
import re
import types
from pathlib import Path

import pytest
import yaml

import eval.run_benchmark as benchmark_module
import training.train_grpo as train_grpo
import training.train_sft as train_sft

ROOT = Path(__file__).parent.parent
MODAL_SCRIPT = ROOT / "scripts" / "modal_pipeline.py"


def _load_modal_pipeline():
    pytest.importorskip("modal")
    import importlib.util

    spec = importlib.util.spec_from_file_location("modal_pipeline", MODAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------ modal script & wiring


def test_modal_pipeline_syntax_and_no_region_pinning():
    source = MODAL_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODAL_SCRIPT))
    assert tree is not None

    # Ensure no @app.function(...) decorator pins a region (1.5x-1.75x pricing).
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                assert kw.arg != "region", f"unexpected region kwarg in {MODAL_SCRIPT}"


def test_modal_pipeline_defaults_and_stage_validation():
    mp = _load_modal_pipeline()
    assert mp.VOLUME_NAME == "kurisu-vol"
    assert mp.SECRET_NAME == "huggingface-secret"
    assert mp.BASE_MODEL == "Qwen/Qwen3.5-4B"
    assert mp.DEFAULT_GPUS == {
        "sft": "A100-40GB",
        "grpo": "A100-80GB",
        "eval": "A100-40GB",
        "export": "L4",
    }
    assert mp.STAGE_TIMEOUTS == {
        "sft": 3600,
        "grpo": 7200,
        "eval": 3600,
        "export": 3600,
    }
    assert mp.EXPORT_QUANTS == ("Q4_K_M", "Q5_K_M", "Q8_0")
    assert mp.validate_stage(" SFT ") == "sft"
    with pytest.raises(ValueError):
        mp.validate_stage("invalid")
    assert mp.resolve_gpu("sft") == "A100-40GB"
    assert mp.resolve_gpu("sft", "H100") == "H100"
    assert mp.resolve_gpu("grpo") == "A100-80GB"


def test_modal_pipeline_cli_args_and_stage_plans():
    mp = _load_modal_pipeline()

    sft_args = mp.build_sft_cli_args(max_steps=5)
    assert "--bf16" in sft_args
    assert "--no-load-in-4bit" in sft_args
    assert "--max-steps" in sft_args and "5" in sft_args
    # Verify args parse cleanly with the real train_sft parser.
    parsed_sft = train_sft.build_parser().parse_args(sft_args)
    assert parsed_sft.bf16 is True
    assert parsed_sft.load_in_4bit is False
    assert parsed_sft.dtype == "bfloat16"
    assert parsed_sft.max_steps == 5
    assert parsed_sft.adapter_dir == mp.VOL_PATHS["sft_adapter"]

    grpo_args = mp.build_grpo_cli_args(max_steps=10)
    parsed_grpo = train_grpo.build_parser().parse_args(grpo_args)
    assert parsed_grpo.sft_adapter == mp.VOL_PATHS["sft_adapter"]
    assert parsed_grpo.bf16 is True
    assert parsed_grpo.load_in_4bit is False
    assert parsed_grpo.dtype == "bfloat16"
    assert parsed_grpo.max_steps == 10
    assert parsed_grpo.adapter_dir == mp.VOL_PATHS["grpo_adapter"]

    eval_args = mp.build_eval_cli_args(
        out_dir="/vol/eval/grpo",
        adapter_path="/vol/checkpoints/grpo_v1",
    )
    parsed_eval = benchmark_module.build_parser().parse_args(eval_args)
    assert parsed_eval.backend == "hf"
    assert parsed_eval.dtype == "bfloat16"
    assert parsed_eval.adapter_dir == "/vol/checkpoints/grpo_v1"
    assert parsed_eval.strip_think is True

    for stage in mp.VALID_STAGES:
        plan = mp.build_stage_plan(stage)
        assert plan["region"] is None
        assert plan["dtype"] == "bfloat16"
        assert plan["base_model"] == "Qwen/Qwen3.5-4B"

    with pytest.raises(ValueError):
        mp.build_sft_cli_args(max_steps=0)
    with pytest.raises(ValueError):
        mp.build_grpo_cli_args(max_steps=-1)


def test_modal_app_functions_have_expected_gpu_timeout_and_no_region():
    mp = _load_modal_pipeline()
    expected = {
        "run_sft_stage": ("A100-40GB", 3600),
        "run_grpo_stage": ("A100-80GB", 7200),
        "run_eval_stage": ("A100-40GB", 3600),
        "run_export_stage": ("L4", 3600),
    }
    for fn_name, (gpu, _) in expected.items():
        fn = getattr(mp, fn_name)
        assert fn._spec_.gpus == gpu
        assert fn._spec_.secrets
        assert "/vol" in fn._spec_.volumes

    # Verify timeout values and absence of region on @app.function decorators.
    tree = ast.parse(MODAL_SCRIPT.read_text(encoding="utf-8"), filename=str(MODAL_SCRIPT))
    found: dict[str, int | None] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in expected:
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "function"
                ):
                    kw_map = {kw.arg: kw.value for kw in dec.keywords if kw.arg}
                    assert "region" not in kw_map
                    timeout_node = kw_map.get("timeout")
                    assert timeout_node is not None
                    # Resolves STAGE_TIMEOUTS["<stage>"].
                    if isinstance(timeout_node, ast.Subscript) and isinstance(
                        timeout_node.slice, ast.Constant
                    ):
                        stage = str(timeout_node.slice.value)
                        found[node.name] = mp.STAGE_TIMEOUTS[stage]
                    elif isinstance(timeout_node, ast.Constant) and isinstance(
                        timeout_node.value, int
                    ):
                        found[node.name] = timeout_node.value
    assert found == {name: timeout for name, (_, timeout) in expected.items()}


# -------------------------------------------- bf16 / LoRA / adapter-path fixes


def test_sft_config_and_lora_exclude_vision_encoder():
    config = yaml.safe_load((ROOT / "configs" / "train_sft.yaml").read_text(encoding="utf-8"))
    lora = train_sft.build_lora_kwargs(config)
    assert lora["task_type"] == "CAUSAL_LM"
    exclude = re.compile(lora["exclude_modules"])

    # Vision encoder layers must be excluded.
    assert exclude.search("model.visual.blocks.0.attn.q_proj")
    assert exclude.search("model.vision_tower.encoder.layers.0.self_attn.q_proj")
    assert exclude.search("vision_model.blocks.1.mlp.gate_proj")
    assert exclude.search("model.mm_projector.linear")

    # Language model layers must NOT be excluded.
    assert not exclude.search("model.language_model.layers.0.self_attn.q_proj")
    assert not exclude.search("model.layers.12.mlp.down_proj")


def test_precision_resolution_and_model_kwargs_bf16():
    config = {"load_in_4bit": True}
    default = train_sft.resolve_precision(config)
    assert default["load_in_4bit"] is True

    native = train_sft.resolve_precision(config, bf16=True)
    assert native == {
        "dtype": "bfloat16",
        "load_in_4bit": False,
        "bf16": True,
        "fp16": False,
    }

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
    )
    kwargs = train_sft.build_model_load_kwargs(
        fake_torch, dtype="bfloat16", load_in_4bit=False, device_map={"": 0}
    )
    assert kwargs == {"dtype": "bf16", "device_map": {"": 0}}
    assert "quantization_config" not in kwargs

    # Fallback from transformers 5.x `dtype` to 4.x `torch_dtype`.
    calls = []

    class OldAutoModel:
        @classmethod
        def from_pretrained(cls, model_id, **kw):
            calls.append(dict(kw))
            if "dtype" in kw:
                raise TypeError("from_pretrained() got an unexpected keyword argument 'dtype'")
            return ("loaded", model_id, kw)

    res = train_sft.load_causal_lm(OldAutoModel, "Qwen/Qwen3.5-4B", kwargs)
    assert res[0] == "loaded"
    assert calls[1]["torch_dtype"] == "bf16"


def test_sft_and_grpo_config_kwargs_gradient_checkpointing_and_bf16(tmp_path):
    sft_cfg = yaml.safe_load((ROOT / "configs" / "train_sft.yaml").read_text(encoding="utf-8"))
    sft_kw = train_sft.build_sft_config_kwargs(
        sft_cfg, tmp_path, use_bf16=True, max_steps=5
    )
    assert sft_kw["bf16"] is True
    assert sft_kw["fp16"] is False
    assert sft_kw["gradient_checkpointing"] is True
    assert sft_kw["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert sft_kw["max_steps"] == 5
    assert sft_kw["save_strategy"] == "no"
    assert sft_kw["eval_strategy"] == "no"
    assert sft_kw["per_device_eval_batch_size"] == sft_cfg["per_device_train_batch_size"]

    # _construct_sft_config handles transformers 5.x warmup_steps + TRL max_length.
    class ModernSFTConfig:
        def __init__(
            self,
            *,
            output_dir,
            per_device_train_batch_size,
            per_device_eval_batch_size,
            gradient_accumulation_steps,
            learning_rate,
            num_train_epochs,
            lr_scheduler_type,
            logging_steps,
            save_strategy,
            eval_strategy,
            seed,
            gradient_checkpointing,
            gradient_checkpointing_kwargs,
            bf16,
            fp16,
            max_steps,
            warmup_steps,
            max_length,
            completion_only_loss,
        ):
            self.warmup_steps = warmup_steps
            self.max_length = max_length
            self.completion_only_loss = completion_only_loss

    built = train_sft._construct_sft_config(
        ModernSFTConfig,
        sft_kw,
        warmup_ratio=0.05,
        max_seq_length=4096,
        responses_only=True,
    )
    assert built.warmup_steps == 0.05
    assert built.max_length == 4096
    assert built.completion_only_loss is True

    grpo_cfg = yaml.safe_load((ROOT / "configs" / "train_grpo.yaml").read_text(encoding="utf-8"))
    grpo_kw = train_grpo.build_grpo_config_kwargs(
        grpo_cfg, tmp_path, use_bf16=True, max_steps=12
    )
    assert grpo_kw["bf16"] is True
    assert grpo_kw["fp16"] is False
    assert grpo_kw["gradient_checkpointing"] is True
    assert grpo_kw["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert grpo_kw["max_steps"] == 12


def test_adapter_path_alias_and_resolution(tmp_path):
    # Direct adapter directory.
    direct = tmp_path / "sft_v1"
    direct.mkdir()
    (direct / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert train_sft.resolve_adapter_dir(direct) == direct

    # Nested <run>/adapter directory.
    nested_root = tmp_path / "sft_run"
    nested = nested_root / "adapter"
    nested.mkdir(parents=True)
    (nested / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert train_sft.resolve_adapter_dir(nested_root) == nested

    # --adapter-path works in both train_grpo and run_benchmark parsers.
    grpo_parsed = train_grpo.build_parser().parse_args(
        ["--adapter-path", str(direct)]
    )
    assert grpo_parsed.sft_adapter == str(direct)

    eval_parsed = benchmark_module.build_parser().parse_args(
        ["--input", "eval.jsonl", "--backend", "hf", "--adapter-path", str(direct)]
    )
    assert eval_parsed.adapter_dir == str(direct)
