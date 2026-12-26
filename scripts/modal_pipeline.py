"""Modal GPU pipeline for Kurisu-4B-Research (native bf16, zero region pinning).

Stages:
    sft    -- Stage-1 SFT on /vol/splits/sft_{train,val}.jsonl -> /vol/checkpoints/sft_v1
    grpo   -- Stage-2 GRPO/RLVR from sft_v1 on grpo_train.jsonl -> /vol/checkpoints/grpo_v1
    eval   -- 200-task locked benchmark (base, sft, grpo) -> /vol/eval/
    export -- Merge LoRA into bf16 + GGUF (Q4_K_M, Q5_K_M, Q8_0) + optional HF push

Usage:
    modal run scripts/modal_pipeline.py --stage sft --max-steps 5
    modal run scripts/modal_pipeline.py --stage sft
    modal run scripts/modal_pipeline.py --stage grpo
    modal run scripts/modal_pipeline.py --stage eval
    modal run scripts/modal_pipeline.py --stage export --hf-repo <user>/Kurisu-4B-Research
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import modal

# ---------------------------------------------------------------------------
# Constants (no region pinned to avoid Modal's 1.5x-1.75x pricing multiplier)
# ---------------------------------------------------------------------------

APP_NAME = "kurisu-research-pipeline"
VOLUME_NAME = "kurisu-vol"
SECRET_NAME = "huggingface-secret"
VOLUME_MOUNT = "/vol"
REMOTE_REPO_DIR = "/root/kurisu-research"
LLAMA_CPP_DIR = "/opt/llama.cpp"

BASE_MODEL = "Qwen/Qwen3.5-4B"
MODEL_NAME = "Kurisu-4B-Research"
EXPORT_QUANTS: tuple[str, ...] = ("Q4_K_M", "Q5_K_M", "Q8_0")
VALID_STAGES: tuple[str, ...] = ("sft", "grpo", "eval", "export")

DEFAULT_GPUS: dict[str, str] = {
    "sft": "A100-40GB",
    "grpo": "A100-80GB",
    "eval": "A100-40GB",
    "export": "L4",
}

STAGE_TIMEOUTS: dict[str, int] = {
    "sft": 3600,
    "grpo": 7200,
    "eval": 3600,
    "export": 3600,
}

VOL_PATHS: dict[str, str] = {
    "sft_train": f"{VOLUME_MOUNT}/splits/sft_train.jsonl",
    "sft_val": f"{VOLUME_MOUNT}/splits/sft_val.jsonl",
    "grpo_train": f"{VOLUME_MOUNT}/splits/grpo_train.jsonl",
    "eval_test": f"{VOLUME_MOUNT}/splits/eval_test.jsonl",
    "sft_adapter": f"{VOLUME_MOUNT}/checkpoints/sft_v1",
    "grpo_adapter": f"{VOLUME_MOUNT}/checkpoints/grpo_v1",
    "eval_dir": f"{VOLUME_MOUNT}/eval",
    "release_dir": f"{VOLUME_MOUNT}/release",
    "merged_dir": f"{VOLUME_MOUNT}/release/merged_bf16",
}

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_IGNORE: tuple[str, ...] = (
    ".git",
    ".git/**",
    ".venv",
    ".venv/**",
    "__pycache__",
    "**/__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "artifacts",
    "artifacts/**",
    "outputs",
    "outputs/**",
    "runs",
    "runs/**",
    "*.gguf",
    "*.safetensors",
    "*.pyc",
)

# ---------------------------------------------------------------------------
# Pure-Python helpers (unit-testable offline)
# ---------------------------------------------------------------------------


def validate_stage(stage: str) -> str:
    """Normalize and validate the requested pipeline stage name."""
    normalized = stage.strip().lower()
    if normalized not in VALID_STAGES:
        raise ValueError(f"invalid stage {stage!r}; expected one of {VALID_STAGES}")
    return normalized


def resolve_gpu(stage: str, gpu_override: str | None = None) -> str:
    """Return explicit GPU override or the stage's default Modal GPU."""
    validated = validate_stage(stage)
    if gpu_override and gpu_override.strip():
        return gpu_override.strip()
    return DEFAULT_GPUS[validated]


def build_sft_cli_args(
    *,
    config_path: str = f"{REMOTE_REPO_DIR}/configs/train_sft.yaml",
    train_file: str = VOL_PATHS["sft_train"],
    val_file: str = VOL_PATHS["sft_val"],
    output_dir: str = f"{VOL_PATHS['sft_adapter']}/_trainer",
    adapter_dir: str = VOL_PATHS["sft_adapter"],
    max_steps: int | None = None,
) -> list[str]:
    """Build CLI args for ``training.train_sft.main`` in native bf16."""
    args = [
        "--config",
        config_path,
        "--train-file",
        train_file,
        "--val-file",
        val_file,
        "--output-dir",
        output_dir,
        "--adapter-dir",
        adapter_dir,
        "--bf16",
        "--no-load-in-4bit",
        "--dtype",
        "bfloat16",
    ]
    if max_steps is not None:
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        args.extend(["--max-steps", str(int(max_steps))])
    return args


def build_grpo_cli_args(
    *,
    config_path: str = f"{REMOTE_REPO_DIR}/configs/train_grpo.yaml",
    train_file: str = VOL_PATHS["grpo_train"],
    sft_adapter: str = VOL_PATHS["sft_adapter"],
    output_dir: str = f"{VOL_PATHS['grpo_adapter']}/_trainer",
    adapter_dir: str = VOL_PATHS["grpo_adapter"],
    max_steps: int | None = None,
) -> list[str]:
    """Build CLI args for ``training.train_grpo.main`` in native bf16."""
    args = [
        "--config",
        config_path,
        "--train-file",
        train_file,
        "--adapter-path",
        sft_adapter,
        "--output-dir",
        output_dir,
        "--adapter-dir",
        adapter_dir,
        "--bf16",
        "--no-load-in-4bit",
        "--dtype",
        "bfloat16",
    ]
    if max_steps is not None:
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        args.extend(["--max-steps", str(int(max_steps))])
    return args


def build_eval_cli_args(
    *,
    input_file: str = VOL_PATHS["eval_test"],
    out_dir: str,
    model: str = BASE_MODEL,
    adapter_path: str | None = None,
    max_tokens: int = 1024,
) -> list[str]:
    """Build CLI args for ``eval.run_benchmark.main`` in native bf16."""
    args = [
        "--input",
        input_file,
        "--backend",
        "hf",
        "--model",
        model,
        "--dtype",
        "bfloat16",
        "--temperature",
        "0.0",
        "--max-tokens",
        str(int(max_tokens)),
        "--strip-think",
        "--resume",
        "--out-dir",
        out_dir,
    ]
    if adapter_path:
        args.extend(["--adapter-path", adapter_path])
    return args


def build_stage_plan(
    stage: str,
    *,
    gpu: str | None = None,
    max_steps: int | None = None,
    adapter_path: str | None = None,
    hf_repo: str | None = None,
    quants: tuple[str, ...] = EXPORT_QUANTS,
) -> dict[str, Any]:
    """Return a JSON-serializable execution plan for any stage."""
    validated = validate_stage(stage)
    plan: dict[str, Any] = {
        "stage": validated,
        "gpu": resolve_gpu(validated, gpu),
        "timeout": STAGE_TIMEOUTS[validated],
        "region": None,
        "base_model": BASE_MODEL,
        "dtype": "bfloat16",
    }
    if validated == "sft":
        plan["args"] = build_sft_cli_args(max_steps=max_steps)
        plan["adapter_out"] = VOL_PATHS["sft_adapter"]
    elif validated == "grpo":
        plan["args"] = build_grpo_cli_args(
            sft_adapter=adapter_path or VOL_PATHS["sft_adapter"],
            max_steps=max_steps,
        )
        plan["adapter_out"] = VOL_PATHS["grpo_adapter"]
    elif validated == "eval":
        plan["eval_dir"] = VOL_PATHS["eval_dir"]
        plan["runs"] = {
            "base": None,
            "sft": VOL_PATHS["sft_adapter"],
            "grpo": adapter_path or VOL_PATHS["grpo_adapter"],
        }
    elif validated == "export":
        plan["adapter_in"] = adapter_path or VOL_PATHS["grpo_adapter"]
        plan["merged_dir"] = VOL_PATHS["merged_dir"]
        plan["release_dir"] = VOL_PATHS["release_dir"]
        plan["quants"] = list(quants)
        plan["hf_repo"] = hf_repo or None
    return plan


# ---------------------------------------------------------------------------
# Cached Modal Images, Volume, Secret, App
# ---------------------------------------------------------------------------

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .env(
        {
            "HF_HOME": "/root/.cache/huggingface",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .pip_install(
        "torch>=2.5.0",
        extra_options="--extra-index-url https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "transformers>=5.2.0",
        "trl",
        "peft",
        "accelerate",
        "bitsandbytes",
        "datasets",
        "safetensors",
        "huggingface_hub",
        "PyYAML>=6.0",
        "pydantic>=2.0",
    )
    .add_local_dir(
        REPO_ROOT,
        remote_path=REMOTE_REPO_DIR,
        copy=True,
        ignore=list(REPO_IGNORE),
    )
    .run_commands(f"pip install --no-deps -e {REMOTE_REPO_DIR}")
)

export_image = (
    train_image.apt_install(
        "git",
        "cmake",
        "build-essential",
        "libcurl4-openssl-dev",
    )
    # Install only converter runtime deps so transformers>=5.2.0 is never downgraded.
    .pip_install("gguf>=0.10.0", "sentencepiece", "protobuf", "numpy")
    .run_commands(
        f"git clone --depth 1 https://github.com/ggml-org/llama.cpp.git {LLAMA_CPP_DIR}",
        f"cmake -S {LLAMA_CPP_DIR} -B {LLAMA_CPP_DIR}/build -DGGML_CUDA=OFF",
        f"cmake --build {LLAMA_CPP_DIR}/build --target llama-quantize -j$(nproc)",
    )
)

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name(SECRET_NAME)
app = modal.App(APP_NAME)


# ---------------------------------------------------------------------------
# Remote Stage Functions (no region pinning)
# ---------------------------------------------------------------------------


def _ensure_repo_cwd() -> None:
    os.chdir(REMOTE_REPO_DIR)
    if REMOTE_REPO_DIR not in sys.path:
        sys.path.insert(0, REMOTE_REPO_DIR)


@app.function(
    image=train_image,
    gpu=DEFAULT_GPUS["sft"],
    timeout=STAGE_TIMEOUTS["sft"],
    volumes={VOLUME_MOUNT: vol},
    secrets=[hf_secret],
)
def run_sft_stage(max_steps: int | None = None) -> dict[str, Any]:
    """Run Stage-1 SFT in native bf16 and commit adapter to /vol/checkpoints/sft_v1."""
    _ensure_repo_cwd()
    from training.train_sft import main as sft_main

    vol.reload()
    args = build_sft_cli_args(max_steps=max_steps)
    print(f"[sft] running training.train_sft {' '.join(args)}")
    rc = sft_main(args)
    if rc != 0:
        raise RuntimeError(f"training.train_sft exited with code {rc}")
    vol.commit()
    return {
        "stage": "sft",
        "adapter_dir": VOL_PATHS["sft_adapter"],
        "max_steps": max_steps,
        "status": "ok",
    }


@app.function(
    image=train_image,
    gpu=DEFAULT_GPUS["grpo"],
    timeout=STAGE_TIMEOUTS["grpo"],
    volumes={VOLUME_MOUNT: vol},
    secrets=[hf_secret],
)
def run_grpo_stage(
    adapter_path: str | None = None,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run Stage-2 GRPO/RLVR from sft_v1 and commit to /vol/checkpoints/grpo_v1."""
    _ensure_repo_cwd()
    from training.train_grpo import main as grpo_main

    vol.reload()
    sft_adapter = adapter_path or VOL_PATHS["sft_adapter"]
    args = build_grpo_cli_args(sft_adapter=sft_adapter, max_steps=max_steps)
    print(f"[grpo] running training.train_grpo {' '.join(args)}")
    rc = grpo_main(args)
    if rc != 0:
        raise RuntimeError(f"training.train_grpo exited with code {rc}")
    vol.commit()
    return {
        "stage": "grpo",
        "sft_adapter": sft_adapter,
        "adapter_dir": VOL_PATHS["grpo_adapter"],
        "max_steps": max_steps,
        "status": "ok",
    }


@app.function(
    image=train_image,
    gpu=DEFAULT_GPUS["eval"],
    timeout=STAGE_TIMEOUTS["eval"],
    volumes={VOLUME_MOUNT: vol},
    secrets=[hf_secret],
)
def run_eval_stage(
    adapter_path: str | None = None,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    """Evaluate base, sft, and grpo on the 200-task locked test set."""
    _ensure_repo_cwd()
    from eval.compare_runs import compare_runs
    from eval.run_benchmark import main as benchmark_main
    from training.train_sft import resolve_adapter_dir

    vol.reload()
    eval_root = Path(VOL_PATHS["eval_dir"])
    eval_root.mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[str, str | None]] = [
        ("base", None),
        ("sft", str(resolve_adapter_dir(VOL_PATHS["sft_adapter"]))),
        ("grpo", str(resolve_adapter_dir(adapter_path or VOL_PATHS["grpo_adapter"]))),
    ]

    summaries: dict[str, dict[str, Any]] = {}
    run_summary_paths: dict[str, Path] = {}
    for label, adapter in candidates:
        if adapter is not None and not Path(adapter).exists():
            print(f"[eval] skipping {label!r}: adapter not found at {adapter}")
            continue
        out_dir = eval_root / label
        args = build_eval_cli_args(
            out_dir=str(out_dir),
            adapter_path=adapter,
            max_tokens=max_tokens,
        )
        print(f"[eval] evaluating {label!r}: eval.run_benchmark {' '.join(args)}")
        rc = benchmark_main(args)
        if rc != 0:
            raise RuntimeError(f"eval.run_benchmark failed for {label!r} (code {rc})")
        summary_path = out_dir / "summary.json"
        summaries[label] = json.loads(summary_path.read_text(encoding="utf-8"))
        run_summary_paths[label] = summary_path
        vol.commit()

    comparison_md = ""
    if run_summary_paths:
        md_path = eval_root / "comparison.md"
        comparison_md = compare_runs(run_summary_paths, md_path)
        json_path = eval_root / "comparison.json"
        json_path.write_text(
            json.dumps(summaries, indent=2) + "\n", encoding="utf-8"
        )
        vol.commit()
        print("\n" + comparison_md)

    return {
        "stage": "eval",
        "eval_dir": str(eval_root),
        "evaluated": list(run_summary_paths.keys()),
        "comparison_md": comparison_md,
        "status": "ok",
    }


@app.function(
    image=export_image,
    gpu=DEFAULT_GPUS["export"],
    timeout=STAGE_TIMEOUTS["export"],
    volumes={VOLUME_MOUNT: vol},
    secrets=[hf_secret],
)
def run_export_stage(
    adapter_path: str | None = None,
    hf_repo: str | None = None,
    quants: list[str] | None = None,
) -> dict[str, Any]:
    """Merge final LoRA into bf16 weights, convert to GGUF, optionally push to HF."""
    _ensure_repo_cwd()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from training.export_gguf import (
        planned_outputs,
        render_modelfile,
        write_checksum_manifest,
    )
    from training.sanitize import sanitize_tokenizer_config
    from training.train_sft import load_causal_lm, resolve_adapter_dir

    vol.reload()
    resolved_adapter = resolve_adapter_dir(adapter_path or VOL_PATHS["grpo_adapter"])
    if not resolved_adapter.exists():
        raise FileNotFoundError(f"adapter not found: {resolved_adapter}")

    target_quants = tuple(q.upper() for q in (quants or list(EXPORT_QUANTS)))
    release_dir = Path(VOL_PATHS["release_dir"])
    merged_dir = Path(VOL_PATHS["merged_dir"])
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    release_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    print(f"[export] merging {BASE_MODEL} + {resolved_adapter} in native bf16")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = load_causal_lm(
        AutoModelForCausalLM,
        BASE_MODEL,
        {"dtype": torch.bfloat16, "device_map": "auto"},
    )
    merged_model = PeftModel.from_pretrained(base_model, str(resolved_adapter))
    merged_model = merged_model.merge_and_unload()
    merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    sanitize_tokenizer_config(merged_dir)

    # Free GPU memory before running CPU-based llama.cpp conversion/quantization.
    del merged_model, base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_gguf = Path("/tmp") / f"{MODEL_NAME}.bf16.gguf"
    convert_cmd = [
        sys.executable,
        f"{LLAMA_CPP_DIR}/convert_hf_to_gguf.py",
        str(merged_dir),
        "--outfile",
        str(base_gguf),
        "--outtype",
        "bf16",
    ]
    print(f"[export] converting HF -> bf16 GGUF: {' '.join(convert_cmd)}")
    subprocess.run(convert_cmd, check=True)

    quantize_bin = f"{LLAMA_CPP_DIR}/build/bin/llama-quantize"
    gguf_outputs = planned_outputs(release_dir, target_quants, MODEL_NAME)
    for target in gguf_outputs:
        quant = target.name.split(".", 1)[1].removesuffix(".gguf")
        q_cmd = [quantize_bin, str(base_gguf), str(target), quant]
        print(f"[export] quantizing {quant}: {' '.join(q_cmd)}")
        subprocess.run(q_cmd, check=True)

    if base_gguf.exists():
        base_gguf.unlink()

    modelfile_path = release_dir / "Modelfile"
    modelfile_path.write_text(
        render_modelfile(MODEL_NAME, target_quants[0]),
        encoding="utf-8",
    )
    manifest_path = write_checksum_manifest(release_dir)
    vol.commit()

    uploaded_url: str | None = None
    if hf_repo:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN not found in huggingface-secret")
        api = HfApi(token=token)
        api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)
        print(f"[export] uploading {release_dir} -> https://huggingface.co/{hf_repo}")
        api.upload_folder(
            folder_path=str(release_dir),
            repo_id=hf_repo,
            repo_type="model",
        )
        uploaded_url = f"https://huggingface.co/{hf_repo}"

    vol.commit()
    return {
        "stage": "export",
        "merged_dir": str(merged_dir),
        "gguf_files": [str(p) for p in gguf_outputs],
        "modelfile": str(modelfile_path),
        "manifest": str(manifest_path),
        "hf_url": uploaded_url,
        "status": "ok",
    }


# ---------------------------------------------------------------------------
# Local Entrypoint
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def main(
    stage: str,
    gpu: str = "",
    max_steps: int = 0,
    adapter_path: str = "",
    hf_repo: str = "",
    max_tokens: int = 1024,
) -> None:
    """Dispatch one pipeline stage on Modal with optional GPU/step overrides."""
    validated = validate_stage(stage)
    selected_gpu = resolve_gpu(validated, gpu or None)
    effective_max_steps = max_steps if max_steps > 0 else None
    effective_adapter = adapter_path.strip() or None
    effective_hf_repo = hf_repo.strip() or None

    print(
        json.dumps(
            build_stage_plan(
                validated,
                gpu=selected_gpu,
                max_steps=effective_max_steps,
                adapter_path=effective_adapter,
                hf_repo=effective_hf_repo,
            ),
            indent=2,
        )
    )

    if validated == "sft":
        result = run_sft_stage.with_options(gpu=selected_gpu).remote(
            max_steps=effective_max_steps
        )
    elif validated == "grpo":
        result = run_grpo_stage.with_options(gpu=selected_gpu).remote(
            adapter_path=effective_adapter,
            max_steps=effective_max_steps,
        )
    elif validated == "eval":
        result = run_eval_stage.with_options(gpu=selected_gpu).remote(
            adapter_path=effective_adapter,
            max_tokens=max_tokens,
        )
    elif validated == "export":
        result = run_export_stage.with_options(gpu=selected_gpu).remote(
            adapter_path=effective_adapter,
            hf_repo=effective_hf_repo,
        )
    else:  # pragma: no cover - guarded by validate_stage
        raise ValueError(f"unsupported stage: {validated}")

    print("\n=== Stage Result ===")
    print(json.dumps(result, indent=2))
