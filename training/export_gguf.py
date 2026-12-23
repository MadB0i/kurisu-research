"""GGUF export CLI + Ollama Modelfile generator (CPU-safe dry-run).

    python -m training.export_gguf --adapter-dir outputs/grpo/adapter \
        --output-dir outputs/gguf --quants Q4_K_M Q5_K_M Q8_0 \
        --model-name Kurisu-4B-Research [--dry-run]

Output names are standardized to `<model-name>.<QUANT>.gguf` with a
SHA256SUMS.txt manifest. Actual quantization runs an external
llama.cpp converter supplied via --converter-cmd (template tokens
{input}, {output}, {quant}); --dry-run only validates paths/names.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
from collections.abc import Sequence
from pathlib import Path

from kurisu_research.prompts import SYSTEM_PROMPT

_QUANT_RE = re.compile(r"^[A-Z0-9][A-Z0-9_]*$")
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def render_modelfile(
    model_name: str = "Kurisu-4B-Research",
    quant: str = "Q4_K_M",
) -> str:
    """Render packaging/Modelfile with the canonical Kurisu system prompt."""
    system = SYSTEM_PROMPT.rstrip("\n")
    return (
        f"FROM ./{model_name}.{quant}.gguf\n"
        "\n"
        'SYSTEM """\n'
        f"{system}\n"
        '"""\n'
        "\n"
        "PARAMETER temperature 0.1\n"
        "PARAMETER top_p 0.9\n"
        "PARAMETER num_ctx 8192\n"
    )


def planned_outputs(
    output_dir: str | Path,
    quants: Sequence[str],
    model_name: str = "Kurisu-4B-Research",
) -> list[Path]:
    if not _MODEL_NAME_RE.fullmatch(model_name):
        raise ValueError(f"invalid model name: {model_name!r}")
    paths: list[Path] = []
    for quant in quants:
        normalized = quant.upper()
        if not _QUANT_RE.fullmatch(normalized):
            raise ValueError(f"invalid GGUF quant: {quant!r}")
        paths.append(Path(output_dir) / f"{model_name}.{normalized}.gguf")
    return paths


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_checksum_manifest(output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    manifest = output_dir / "SHA256SUMS.txt"
    lines: list[str] = []
    for gguf in sorted(output_dir.glob("*.gguf")):
        lines.append(f"{sha256_file(gguf)}  {gguf.name}")
    manifest.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return manifest


def export_gguf(
    adapter_dir: str | Path,
    output_dir: str | Path,
    quants: Sequence[str],
    *,
    model_name: str = "Kurisu-4B-Research",
    converter_cmd: str | None = None,
) -> list[Path]:
    """Convert an adapter/HF dir to GGUF files via an external converter."""
    adapter_dir = Path(adapter_dir)
    if not adapter_dir.exists():
        raise FileNotFoundError(f"adapter dir not found: {adapter_dir}")
    from training.sanitize import sanitize_tokenizer_config

    sanitize_tokenizer_config(adapter_dir)
    outputs = planned_outputs(output_dir, quants, model_name)
    if converter_cmd is None:
        raise RuntimeError(
            "GGUF conversion requires a llama.cpp converter; pass "
            "--converter-cmd with {input}/{output}/{quant} placeholders, "
            "or use --dry-run to validate naming/paths."
        )
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    for target in outputs:
        quant = target.name.split(".", 1)[1].removesuffix(".gguf")
        command = converter_cmd.format(
            input=str(adapter_dir), output=str(target), quant=quant
        )
        subprocess.run(shlex.split(command), check=True)
    write_checksum_manifest(output_path)
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="training.export_gguf", description="Export GGUFs + SHA256 manifest."
    )
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--output-dir", default="outputs/gguf")
    parser.add_argument("--quants", nargs="+", default=["Q4_K_M", "Q5_K_M", "Q8_0"])
    parser.add_argument("--model-name", default="Kurisu-4B-Research")
    parser.add_argument("--converter-cmd", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-missing-adapter", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        outputs = planned_outputs(args.output_dir, args.quants, args.model_name)
        if not args.dry_run or not args.allow_missing_adapter:
            if not Path(args.adapter_dir).exists():
                raise FileNotFoundError(f"adapter dir not found: {args.adapter_dir}")
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "adapter_dir": args.adapter_dir,
            "model_name": args.model_name,
            "planned_outputs": [str(p) for p in outputs],
            "checksum_manifest": str(Path(args.output_dir) / "SHA256SUMS.txt"),
            "modelfile_from": f"./{args.model_name}.Q4_K_M.gguf",
        }, indent=2))
        return 0
    try:
        export_gguf(
            args.adapter_dir,
            args.output_dir,
            args.quants,
            model_name=args.model_name,
            converter_cmd=args.converter_cmd,
        )
    except (FileNotFoundError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}")
        return 1
    print(json.dumps({"outputs": [str(p) for p in outputs]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
