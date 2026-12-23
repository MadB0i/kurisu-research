"""Phase 4 tests: gold suite, CLI, sanitizer, notebook, demo, card renderers."""

import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

from data.audit_dataset import audit_dataset
from data.build_splits import parse_verdict_ratios  # noqa: F401  (smoke import)
from data.corpora import document_hash, query_hash
from eval.run_benchmark import run_benchmark
from eval.verifier import load_tasks
from kurisu_research import cli as cli_module
from kurisu_research.schema import ResearchTask, Verdict
from release.render_cards import main as render_main
from release.render_cards import render_model_card
from training.sanitize import sanitize_tokenizer_config

ROOT = Path(__file__).parent.parent
GOLD_PATH = ROOT / "eval" / "gold_cases.jsonl"


# ---------------------------------------------------------------- gold suite


def test_gold_suite_structure_and_balance():
    tasks = load_tasks(GOLD_PATH)
    assert len(tasks) == 40
    assert [t.task_id for t in tasks] == [f"GOLD-{i:02d}" for i in range(1, 41)]
    assert Counter(t.expected_verdict.value for t in tasks) == Counter(
        {
            "ANSWERED": 10,
            "PARTIALLY_ANSWERED": 10,
            "CONFLICTING_SOURCES": 10,
            "INSUFFICIENT_EVIDENCE": 10,
        }
    )
    assert Counter(t.domain for t in tasks) == Counter(
        {
            "cs_ai": 8,
            "biomedicine": 8,
            "physics_climate": 8,
            "economics_policy": 8,
            "software_engineering": 8,
        }
    )
    for task in tasks:
        assert 2 <= len(task.sources) <= 4
        assert {s.id for s in task.sources} == {
            f"S{i}" for i in range(1, len(task.sources) + 1)
        }
        if task.expected_verdict is Verdict.CONFLICTING_SOURCES:
            assert len(task.expected_contradiction_pairs) == 1
            pair = task.expected_contradiction_pairs[0]
            assert pair == task.expected_conflicting_sources
            assert len(set(pair)) == 2
        if task.expected_verdict is Verdict.INSUFFICIENT_EVIDENCE:
            assert task.supporting_source_ids == []


def test_gold_suite_no_s1_bias_and_no_leakage():
    tasks = load_tasks(GOLD_PATH)
    positions = Counter(s for t in tasks for s in t.supporting_source_ids)
    assert positions["S1"] >= 5
    assert positions["S2"] >= 5
    assert positions["S3"] + positions["S4"] >= 10
    assert len({query_hash(t.query) for t in tasks}) == 40
    doc_hashes = [document_hash(s.text) for t in tasks for s in t.sources]
    assert len(doc_hashes) == len(set(doc_hashes))
    # Seed suite untouched at 12 cases.
    assert len(load_tasks(ROOT / "eval" / "seed_cases.jsonl")) == 12


# ----------------------------------------------------------------------- CLI

SOURCE_TEXT = "The appliance stores up to 48 terabytes of compressed documents."
PERFECT = (
    "## Verdict\nANSWERED\n\n"
    "## Synthesis\nThe appliance stores up to 48 terabytes of compressed documents [S1].\n\n"
    '## Evidence\n- [S1] "stores up to 48 terabytes of compressed documents"\n\n'
    "## Contradictions\nNone.\n\n## Missing Evidence\nNone.\n"
)


class FakeClient:
    def __init__(self, output: str):
        self.output = output
        self.calls: list = []

    def complete(self, messages, *, temperature=0.1, max_tokens=1024):
        self.calls.append(messages)
        return self.output


def test_cli_normal_output_with_verification_footer(capsys):
    client = FakeClient(PERFECT)
    code = cli_module.main(
        ["--query", "What does it store?", "--source-text", SOURCE_TEXT],
        client=client,
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "## Verdict" in out
    assert "Verification" in out
    assert "Citation validity: PASS" in out
    assert "Quote grounding: PASS" in out
    assert client.calls


def test_cli_json_output_and_fabricated_citation(tmp_path, capsys):
    source_file = tmp_path / "notes.txt"
    source_file.write_text(SOURCE_TEXT, encoding="utf-8")
    fabricated = PERFECT.replace("[S1]", "[S99]")
    code = cli_module.main(
        [
            "--query", "What does it store?", "--sources", str(source_file),
            "--json",
        ],
        client=FakeClient(fabricated),
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["raw_output"] == fabricated
    assert payload["parsed"]["verdict"] == "ANSWERED"
    assert payload["citation_validity"] == 0.0
    assert payload["fabricated_citations"] == ["S99"]
    assert payload["quote_verification"][0]["status"] == "FAIL"
    assert any("invalid_citation:S99" in f for f in payload["failures"])


def test_cli_source_files_and_strip_think(tmp_path, capsys):
    source_file = tmp_path / "a.md"
    source_file.write_text(SOURCE_TEXT, encoding="utf-8")
    client = FakeClient("<think>hidden</think>\n" + PERFECT)
    code = cli_module.main(
        [
            "--query", "What?", "--sources", str(source_file), "--strip-think",
        ],
        client=client,
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "<think>" not in out
    assert "Citation validity: PASS" in out


# ------------------------------------------------------------------ sanitizer


def test_sanitize_fixes_list_extra_special_tokens_and_is_idempotent(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    config_path = model_dir / "tokenizer_config.json"
    config_path.write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen2Tokenizer",
                "extra_special_tokens": ["<a>", "<b>"],
                "added_tokens_decoder": {"5": "special-five"},
                "bos_token": None,
                "unk_token": " <unk> ",
            }
        ),
        encoding="utf-8",
    )
    assert sanitize_tokenizer_config(model_dir) is True
    cleaned = json.loads(config_path.read_text(encoding="utf-8"))
    assert cleaned["extra_special_tokens"] == {"<a>": "<a>", "<b>": "<b>"}
    assert cleaned["added_tokens_decoder"] == {"5": {"content": "special-five"}}
    assert "bos_token" not in cleaned
    assert cleaned["unk_token"] == "<unk>"
    before = config_path.read_bytes()
    assert sanitize_tokenizer_config(model_dir) is False
    assert config_path.read_bytes() == before


def test_sanitize_missing_and_clean_configs(tmp_path):
    assert sanitize_tokenizer_config(tmp_path / "missing") is False
    model_dir = tmp_path / "clean"
    model_dir.mkdir()
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"extra_special_tokens": {"<a>": "<a>"}}), encoding="utf-8"
    )
    assert sanitize_tokenizer_config(model_dir) is False


# ------------------------------------------------------------------ notebook


def test_kaggle_notebook_is_valid_and_references_real_commands():
    nb = json.loads((ROOT / "notebooks" / "kurisu_4b_kaggle.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert "cells" in nb
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    md_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
    assert code_cells and md_cells
    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    for needle in [
        "python -m training.train_sft",
        "python -m training.train_grpo",
        "python -m data.audit_dataset",
        "python -m training.export_gguf",
        "sanitize_tokenizer_config",
        "MadB0i/kurisu-research-dataset",
        "MadB0i/Kurisu-4B-Research",
        "Qwen/Qwen3.5-4B",
        "HF_TOKEN",
        "Q4_K_M",
    ]:
        assert needle in joined, needle


# ----------------------------------------------------------------- gradio app


def _load_gradio_module():
    spec = importlib.util.spec_from_file_location(
        "kurisu_gradio_app", ROOT / "app" / "gradio_app.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gradio_logic_without_gradio_installed():
    module = _load_gradio_module()
    assert "gradio" not in sys.modules
    assert len(module.DEMO_EXAMPLES) == 3
    verdicts = {e["expected_verdict"] for e in module.DEMO_EXAMPLES}
    assert verdicts == {"CONFLICTING_SOURCES", "INSUFFICIENT_EVIDENCE", "ANSWERED"}
    sources = module.parse_sources_text("[S1] Alpha evidence here.\n\n[S2] Beta evidence.")
    assert [s.id for s in sources] == ["S1", "S2"]


def test_gradio_evaluate_live_response_badges_and_fabricated():
    module = _load_gradio_module()
    sources = [{"id": "S1", "text": SOURCE_TEXT}]
    result = module.evaluate_live_response(PERFECT, "What?", sources)
    assert result["format"]["status"] == "PASS"
    assert result["citation_validity"]["status"] == "PASS"
    assert result["quote_grounding"]["status"] == "PASS"

    flawed = PERFECT.replace("[S1]", "[S99]")
    bad = module.evaluate_live_response(flawed, "What?", sources)
    assert bad["citation_validity"]["status"] == "FAIL"
    assert bad["fabricated_citations"] == ["S99"]


# --------------------------------------------------------------- card renderers


def _perfect_for(task: ResearchTask) -> str:
    verdict = task.expected_verdict or Verdict.ANSWERED
    evidence = "\n".join(
        f'- [{s.id}] "{s.text.split(".")[0].strip()}"' for s in task.sources
    )
    if verdict is Verdict.INSUFFICIENT_EVIDENCE:
        synthesis = "The sources do not provide the requested information [S1]."
        contradictions = "None."
        missing = "- The requested information is missing."
    else:
        synthesis = " ".join(
            f"Finding {i} is reported [S{i}]." for i in range(1, len(task.sources) + 1)
        )
        contradictions = (
            "- [S1] vs [S2]: the sources report different values"
            if verdict is Verdict.CONFLICTING_SOURCES
            else "None."
        )
        missing = "- A detail is missing." if verdict is Verdict.PARTIALLY_ANSWERED else "None."
    return (
        f"## Verdict\n{verdict.value}\n\n## Synthesis\n{synthesis}\n\n"
        f"## Evidence\n{evidence}\n\n## Contradictions\n{contradictions}\n\n"
        f"## Missing Evidence\n{missing}\n"
    )


class _PerfectClient:
    def __init__(self, tasks):
        self.outputs = iter(_perfect_for(t) for t in tasks)

    def complete(self, messages, *, temperature=0.0, max_tokens=1024):
        return next(self.outputs)


def _frontmatter(text: str) -> dict:
    assert text.startswith("---\n")
    end = text.index("\n---\n", 4)
    return yaml.safe_load(text[4:end])


def test_render_cards_from_real_artifacts(tmp_path):
    # Real Phase 2 audit artifact from gold tasks as benchmark rows.
    splits = tmp_path / "splits"
    splits.mkdir()
    gold = load_tasks(GOLD_PATH)
    (splits / "benchmark_test.jsonl").write_text(
        "".join(
            json.dumps({"task_id": t.task_id, "task": t.model_dump(mode="json")}) + "\n"
            for t in gold
        ),
        encoding="utf-8",
    )
    audit_path = tmp_path / "audit_report.json"
    audit, _passed = audit_dataset(splits, report_out=audit_path)

    # Real Phase 3 benchmark summary artifact.
    subset = gold[:4]
    # Adjust perfect client to use gold tasks in order.
    client = _PerfectClient(subset)
    run_dir = tmp_path / "run"
    summary = run_benchmark(subset, client, run_dir, model="fake-gold")

    cards_dir = tmp_path / "cards"
    code = render_main(
        [
            "--dataset-audit", str(audit_path),
            "--benchmark-runs", f"gold={run_dir / 'summary.json'}",
            "--out-dir", str(cards_dir),
        ]
    )
    assert code == 0
    dataset_card = (cards_dir / "DATASET_CARD.md").read_text(encoding="utf-8")
    model_card = (cards_dir / "MODEL_CARD.md").read_text(encoding="utf-8")

    ds_meta = _frontmatter(dataset_card)
    assert ds_meta["license"] == "apache-2.0"
    assert "| benchmark_test | 40 |" in dataset_card
    bench_tokens = audit["splits"]["benchmark_test"]["token_lengths"]
    assert str(bench_tokens["p50"]) in dataset_card
    assert "Cross-split leakage gate passed" in dataset_card

    model_meta = _frontmatter(model_card)
    assert model_meta["license"] == "apache-2.0"
    assert model_meta["base_model"] == "Qwen/Qwen3.5-4B"
    assert model_meta["tags"] == ["research", "citations", "rag", "grpo", "qwen", "gguf"]
    assert "ollama run hf.co/MadB0i/Kurisu-4B-Research-GGUF:Q4_K_M" in model_card
    assert "Kurisu-4B-Research.Q4_K_M.gguf" in model_card
    assert f"{summary['overall_reward']:.6f}" in model_card
    assert "TBD (run benchmark)" not in model_card


def test_render_model_card_no_runs_is_honest_placeholder():
    card = render_model_card(None)
    assert "TBD (run benchmark)" in card
    meta = _frontmatter(card)
    assert meta["tags"] == ["research", "citations", "rag", "grpo", "qwen", "gguf"]


def test_pypi_packaging_is_not_shadowed_by_repo_root():
    # Regression: a top-level packaging/ package in this repo shadowed
    # PyPI's packaging (from packaging import version) and broke
    # transformers imports. The cards code now lives in release/.
    if importlib.util.find_spec("packaging") is None:
        pytest.skip("PyPI packaging is not installed in this environment")
    assert not (ROOT / "packaging").exists()
    result = subprocess.run(
        [
            sys.executable, "-c",
            "import packaging.version; print(packaging.version.__file__)",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    resolved = str(Path(result.stdout.strip()))
    assert "site-packages" in resolved.replace("\\", "/")
