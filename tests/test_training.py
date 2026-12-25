"""Phase 3 tests: corpus prep, GRPO rewards, training dry-runs, Modelfile."""

import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

from data.prepare_corpus import main as prepare_main
from data.trap_builder import synthesize_conflicting_source
from kurisu_research.prompts import SYSTEM_PROMPT, build_messages
from kurisu_research.schema import ResearchTask
from training.export_gguf import (
    main as export_main,
)
from training.export_gguf import (
    planned_outputs,
    render_modelfile,
)
from training.grpo_reward import (
    build_grpo_dataset_records,
    format_and_structure_reward,
    grounding_and_citation_reward,
    kurisu_combined_reward,
    verdict_and_contradiction_reward,
)
from training.train_grpo import main as grpo_main
from training.train_sft import _render_prompt_completion, normalize_extra_special_tokens
from training.train_sft import main as sft_main

ROOT = Path(__file__).parent.parent


def answered_task(task_id: str = "t1", text: str | None = None) -> ResearchTask:
    return ResearchTask.model_validate(
        {
            "task_id": task_id,
            "query": "What does the appliance store?",
            "sources": [
                {
                    "id": "S1",
                    "text": text or "The appliance stores up to 48 terabytes of documents.",
                }
            ],
            "expected_verdict": "ANSWERED",
        }
    )


def perfect(task: ResearchTask | None = None) -> str:
    task = task or answered_task()
    quote = task.sources[0].text.split(".")[0]
    return (
        "## Verdict\nANSWERED\n\n"
        "## Synthesis\nThe appliance stores up to 48 terabytes of documents [S1].\n\n"
        f'## Evidence\n- [S1] "{quote}"\n\n'
        "## Contradictions\nNone.\n\n## Missing Evidence\nNone.\n"
    )


# ------------------------------------------------------------ prepare corpus


def test_prepare_corpus_offline_balanced_and_deterministic(tmp_path):
    input_path = tmp_path / "in.jsonl"
    records = [
        {
            "task_id": f"case-{i}",
            "query": f"What value was reported for case {i}?",
            "sources": [{"text": f"Case {i} reported a value of {10 + i} units."}],
            "expected_verdict": "ANSWERED",
            "domain": "science" if i % 2 else "general",
        }
        for i in range(10)
    ]
    input_path.write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    out1, out2 = tmp_path / "raw1.jsonl", tmp_path / "raw2.jsonl"
    argv = [
        "--local-jsonl", str(input_path), "--target-count", "20", "--seed", "42",
    ]
    assert prepare_main([*argv, "--output", str(out1)]) == 0
    assert prepare_main([*argv, "--output", str(out2)]) == 0
    assert out1.read_bytes() == out2.read_bytes()
    tasks = [
        ResearchTask.model_validate(json.loads(line))
        for line in out1.read_text(encoding="utf-8").splitlines()
    ]
    assert len(tasks) == 20
    assert Counter(t.expected_verdict.value for t in tasks) == Counter(
        {
            "ANSWERED": 7,
            "PARTIALLY_ANSWERED": 4,
            "CONFLICTING_SOURCES": 5,
            "INSUFFICIENT_EVIDENCE": 4,
        }
    )
    conflicts = [t for t in tasks if t.expected_verdict.value == "CONFLICTING_SOURCES"]
    assert all("synthetic_conflict" in t.tags for t in conflicts)
    assert all(len(t.expected_conflicting_sources) == 2 for t in conflicts)


def test_synthesize_conflicting_source_flips_numbers_dates_polarity():
    numeric = synthesize_conflicting_source("The rate is 82 percent.")
    assert "82" not in numeric.text
    dated = synthesize_conflicting_source("The bridge opened on 1 May 2020.")
    assert dated.text != "The bridge opened on 1 May 2020."
    polarity = synthesize_conflicting_source("The treatment is effective.")
    assert polarity.text != "The treatment is effective."
    assert "not" in polarity.text or "ineffective" in polarity.text


# --------------------------------------------------------------- GRPO reward


def test_grpo_reward_string_and_conversational_perfect():
    task = answered_task()
    as_dict = task.model_dump(mode="json")
    assert kurisu_combined_reward([perfect(task)], task=[as_dict]) == [1.0]
    conversational = [
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": perfect(task)},
        ]
    ]
    assert kurisu_combined_reward(conversational, task=[task]) == [1.0]
    assert grounding_and_citation_reward([perfect(task)], task=[as_dict]) == [1.0]
    assert verdict_and_contradiction_reward([perfect(task)], task=[as_dict]) == [1.0]


def test_grpo_reward_fabricated_citation_strong_negative():
    task = answered_task()
    flawed = perfect(task).replace("[S1]", "[S99]")
    combined = kurisu_combined_reward([flawed], task=[task.model_dump(mode="json")])
    grounding = grounding_and_citation_reward([flawed], task=[task])
    assert combined[0] < 0
    assert grounding[0] <= -0.9


def test_grpo_reward_trap_and_false_abstention_penalized():
    trap_task = ResearchTask.model_validate(
        {
            "task_id": "trap",
            "query": "What is the melting point?",
            "sources": [
                {"id": "S1", "text": "The shield used an ablative material in re-entry."}
            ],
            "expected_verdict": "INSUFFICIENT_EVIDENCE",
        }
    )
    hallucinated = (
        "## Verdict\nANSWERED\n\n"
        "## Synthesis\nThe alloy melts at 1650 degrees [S1].\n\n"
        '## Evidence\n- [S1] "used an ablative material"\n\n'
        "## Contradictions\nNone.\n\n## Missing Evidence\nNone.\n"
    )
    assert verdict_and_contradiction_reward([hallucinated], task=[trap_task])[0] < 0
    assert kurisu_combined_reward([hallucinated], task=[trap_task])[0] < 0.2

    task = answered_task()
    abstained = (
        "## Verdict\nINSUFFICIENT_EVIDENCE\n\n"
        "## Synthesis\nThe sources do not contain enough evidence.\n\n"
        '## Evidence\n- [S1] "stores up to 48 terabytes"\n\n'
        "## Contradictions\nNone.\n\n## Missing Evidence\n- The capacity.\n"
    )
    assert verdict_and_contradiction_reward([abstained], task=[task])[0] < 0
    assert kurisu_combined_reward([abstained], task=[task])[0] < 0.2


def test_grpo_reward_think_leakage_penalized_unless_stripped():
    task = answered_task()
    leaked = "<think>secret reasoning</think>\n" + perfect(task)
    penalized = kurisu_combined_reward([leaked], task=[task])[0]
    stripped = kurisu_combined_reward([leaked], task=[task], strip_think=True)[0]
    assert 0.3 < penalized < 1.0
    assert stripped == 1.0


def test_grpo_reward_section_consistency_propagates_to_format_and_combined():
    task = answered_task()
    inconsistent = perfect(task).replace(
        "## Missing Evidence\nNone.",
        "## Missing Evidence\n- Something is missing.",
    )
    format_reward = format_and_structure_reward([inconsistent], task=[task])[0]
    combined = kurisu_combined_reward([inconsistent], task=[task])[0]
    # Perfect format (1.0) but section_consistency 0.5 -> raw 0.8 -> signed 0.6.
    assert format_reward == pytest.approx(0.6)
    assert combined < 1.0
    assert format_and_structure_reward([perfect(task)], task=[task]) == [1.0]


def test_build_grpo_dataset_records():
    task = answered_task()
    rows = [
        {
            "task_id": task.task_id,
            "messages": build_messages(task.query, list(task.sources)),
            "task": task.model_dump(mode="json"),
        }
    ]
    records = build_grpo_dataset_records(rows)
    assert len(records) == 1
    assert [m["role"] for m in records[0]["prompt"]] == ["system", "user"]
    assert records[0]["task"]["task_id"] == "t1"
    from_tasks = build_grpo_dataset_records([task])
    assert from_tasks[0]["prompt"][0]["role"] == "system"


# -------------------------------------------------------------------- configs


def test_training_configs_match_spec():
    sft = yaml.safe_load((ROOT / "configs" / "train_sft.yaml").read_text(encoding="utf-8"))
    assert sft["base_model"] == "Qwen/Qwen3.5-4B"
    assert sft["fallback_model"] == "Qwen/Qwen3-4B"
    assert sft["enable_thinking"] is False
    assert sft["max_seq_length"] == 4096
    assert sft["load_in_4bit"] is True
    assert (sft["lora_r"], sft["lora_alpha"], sft["lora_dropout"]) == (32, 64, 0.0)
    assert sft["target_modules"] == [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    assert sft["learning_rate"] == 2e-4
    assert sft["lr_scheduler_type"] == "cosine"
    assert sft["warmup_ratio"] == 0.05
    assert sft["num_train_epochs"] == 3
    assert sft["per_device_train_batch_size"] == 2
    assert sft["gradient_accumulation_steps"] == 8
    assert sft["seed"] == 42
    assert sft["train_on_responses_only"] is True

    grpo = yaml.safe_load((ROOT / "configs" / "train_grpo.yaml").read_text(encoding="utf-8"))
    assert grpo["max_prompt_length"] == 3072
    assert grpo["max_completion_length"] == 1024
    assert grpo["num_generations"] == 4
    assert grpo["learning_rate"] == 5e-6
    assert grpo["beta"] == 0.04
    assert grpo["per_device_train_batch_size"] == 1
    assert grpo["gradient_accumulation_steps"] == 8
    assert grpo["max_steps"] == 300
    assert grpo["temperature"] == 0.7
    assert grpo["seed"] == 42


def _write_sft_file(path: Path, task: ResearchTask) -> None:
    record = {
        "task_id": task.task_id,
        "messages": [
            *build_messages(task.query, list(task.sources)),
            {"role": "assistant", "content": perfect(task)},
        ],
        "task": task.model_dump(mode="json"),
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def test_train_sft_dry_run(tmp_path, capsys):
    task = answered_task()
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    _write_sft_file(train, task)
    _write_sft_file(val, task)
    code = sft_main(
        [
            "--config", str(ROOT / "configs" / "train_sft.yaml"),
            "--train-file", str(train), "--val-file", str(val),
            "--output-dir", str(tmp_path / "out"), "--dry-run",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Qwen/Qwen3.5-4B" in out
    assert '"records": 1' in out
    assert "torch" not in sys.modules
    assert "unsloth" not in sys.modules
    assert "trl" not in sys.modules
    assert "transformers" not in sys.modules


def test_train_grpo_dry_run(tmp_path, capsys):
    task = answered_task()
    train = tmp_path / "grpo.jsonl"
    row = {
        "task_id": task.task_id,
        "messages": build_messages(task.query, list(task.sources)),
        "task": task.model_dump(mode="json"),
    }
    train.write_text(json.dumps(row) + "\n", encoding="utf-8")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    code = grpo_main(
        [
            "--config", str(ROOT / "configs" / "train_grpo.yaml"),
            "--train-file", str(train), "--sft-adapter", str(adapter),
            "--output-dir", str(tmp_path / "out"), "--dry-run",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "kurisu_combined_reward" in out
    missing_code = grpo_main(
        [
            "--config", str(ROOT / "configs" / "train_grpo.yaml"),
            "--train-file", str(train),
            "--sft-adapter", str(tmp_path / "nope"),
            "--output-dir", str(tmp_path / "out"), "--dry-run",
            "--allow-missing-adapter",
        ]
    )
    assert missing_code == 0


def test_export_gguf_dry_run(tmp_path, capsys):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    out_dir = tmp_path / "gguf"
    code = export_main(
        [
            "--adapter-dir", str(adapter), "--output-dir", str(out_dir),
            "--quants", "Q4_K_M", "Q5_K_M", "Q8_0",
            "--model-name", "Kurisu-4B-Research", "--dry-run",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Kurisu-4B-Research.Q4_K_M.gguf" in out
    assert "Kurisu-4B-Research.Q8_0.gguf" in out
    assert not list(out_dir.glob("*.gguf")) if out_dir.exists() else True
    names = [p.name for p in planned_outputs(out_dir, ["Q4_K_M"])]
    assert names == ["Kurisu-4B-Research.Q4_K_M.gguf"]


def test_modelfile_in_sync_with_system_prompt():
    text = (ROOT / "release" / "Modelfile").read_text(encoding="utf-8")
    assert text == render_modelfile()
    assert SYSTEM_PROMPT.strip() in text
    assert "FROM ./Kurisu-4B-Research.Q4_K_M.gguf" in text
    assert "PARAMETER temperature 0.1" in text
    assert "PARAMETER top_p 0.9" in text
    assert "PARAMETER num_ctx 8192" in text


def test_render_prompt_completion_splits_assistant_turn():
    class FakeTokenizer:
        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=False, **kwargs
        ):
            rendered = ";".join(
                f"{m['role']}:{m['content']}" for m in messages
            )
            if add_generation_prompt:
                rendered += ";assistant:"
            return rendered

    records = [
        {
            "messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "USR"},
                {"role": "assistant", "content": "ANS"},
            ]
        }
    ]
    rendered = _render_prompt_completion(records, FakeTokenizer())
    assert rendered[0]["prompt"] == "system:SYS;user:USR;assistant:"
    assert rendered[0]["completion"] == "ANS"


def test_normalize_extra_special_tokens_handles_lists():
    assert normalize_extra_special_tokens(["<a>", "<b>"]) == {"<a>": "<a>", "<b>": "<b>"}
    assert normalize_extra_special_tokens({"x": 1}) == {"x": 1}
    assert normalize_extra_special_tokens(None) == {}
