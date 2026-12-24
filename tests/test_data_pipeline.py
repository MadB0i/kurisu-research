"""Phase 2 tests: corpora, traps, distillation, splits, audit (all offline)."""

import json
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import pytest

import data.distill_sft as distill_module
from data.audit_dataset import audit_dataset
from data.audit_dataset import main as audit_main
from data.build_splits import build_splits
from data.corpora import (
    document_hash,
    hf_record_to_task,
    load_jsonl_tasks,
    normalize_whitespace,
    query_hash,
    truncate_doc_text,
    truncate_to_sentences,
)
from data.distill_sft import UrllibChatClient, distill_tasks
from data.distill_sft import build_parser as distill_parser
from data.distill_sft import main as distill_main
from data.prepare_corpus import build_balanced_pool, prompt_token_count
from data.prepare_corpus import build_parser as prepare_parser
from data.trap_builder import (
    make_contradiction_case,
    make_partial_evidence_case,
    make_unanswerable_trap,
    shuffle_and_pad_sources,
)
from kurisu_research.prompts import build_messages
from kurisu_research.schema import ResearchTask, Verdict


def make_task(
    task_id: str = "t1",
    query: str = "What does the appliance store?",
    texts: list[str] | None = None,
    verdict: str = "ANSWERED",
    supporting: list[str] | None = None,
    conflicting: list[str] | None = None,
) -> ResearchTask:
    texts = texts or ["The appliance stores up to 48 terabytes of documents."]
    return ResearchTask.model_validate(
        {
            "task_id": task_id,
            "query": query,
            "sources": [
                {"id": f"S{i + 1}", "text": text} for i, text in enumerate(texts)
            ],
            "expected_verdict": verdict,
            "supporting_source_ids": supporting if supporting is not None else ["S1"],
            "expected_conflicting_sources": conflicting or [],
        }
    )


def perfect_output(task: ResearchTask) -> str:
    return (
        "## Verdict\nANSWERED\n\n"
        "## Synthesis\nThe appliance stores up to 48 terabytes of documents [S1].\n\n"
        '## Evidence\n- [S1] "stores up to 48 terabytes of documents"\n\n'
        "## Contradictions\nNone.\n\n"
        "## Missing Evidence\nNone.\n"
    )


# ---------------------------------------------------------------- corpora


def test_local_jsonl_ingestion_normalizes_ids_whitespace_and_dedupes(tmp_path):
    path = tmp_path / "raw.jsonl"
    records = [
        {
            "id": "raw-1",
            "question": "  What   is\n stored?  ",
            "sources": [
                {"source_id": "doc-9", "content": "  Alpha   stores things. "},
                {"source_id": "doc-7", "body": "Beta   adds redundancy."},
                {"source_id": "doc-9-copy", "text": "Alpha stores things."},
            ],
            "expected_verdict": "ANSWERED",
            "supporting_ids": ["doc-9"],
        }
    ]
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    (task,) = load_jsonl_tasks(path)
    assert task.task_id == "raw-1"
    assert task.query == "What is stored?"
    assert [s.id for s in task.sources] == ["S1", "S2"]
    assert task.sources[0].text == "Alpha stores things."
    assert task.supporting_source_ids == ["S1"]
    assert task.domain == "general"
    assert task.origin == "manual"
    assert task.difficulty == "medium"
    assert task.tags == []


def test_document_and_query_hashing_are_deterministic():
    assert document_hash("Alpha  stores\nthings.") == document_hash("Alpha stores things.")
    assert document_hash("Alpha stores things.") != document_hash("Alpha stores data.")
    assert query_hash("What Is Stored?!") == query_hash("what is stored")
    assert normalize_whitespace(" a\t b\n\n c ") == "a b c"


def test_hf_converters_offline_squad_v2_and_hotpot():
    impossible = hf_record_to_task(
        "squad_v2",
        {
            "id": "q1",
            "question": "What is unanswerable?",
            "context": "Some context sentence.",
            "is_impossible": True,
            "answers": {"text": []},
        },
    )
    assert impossible.expected_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert impossible.supporting_source_ids == []

    hotpot = hf_record_to_task(
        "hotpot_qa",
        {
            "id": "h1",
            "question": "Which city?",
            "context": {
                "title": ["Paris", "London"],
                "sentences": [["Paris is in France."], ["London is in England."]],
            },
            "supporting_facts": {"title": ["London"]},
        },
    )
    assert [s.id for s in hotpot.sources] == ["S1", "S2"]
    assert hotpot.supporting_source_ids == ["S2"]
    assert hotpot.expected_verdict is Verdict.ANSWERED


def test_truncate_helpers_preserve_sentences_and_evidence():
    sentence = "Alpha beta gamma delta epsilon zeta eta theta."
    text = " ".join([sentence] * 200)
    truncated = truncate_to_sentences(text, max_chars=1800)
    assert len(truncated) <= 1800
    assert truncated.endswith(".")
    assert text.startswith(truncated)

    evidence = "The seed lexicon consists of positive predicates."
    long_text = " ".join([sentence] * 100) + " " + evidence + " " + " ".join(
        [sentence] * 100
    )
    protected = truncate_doc_text(long_text, max_chars=1800, evidence=evidence)
    assert len(protected) <= 1800
    assert evidence in protected


def test_qasper_converter_builds_concise_evidence_sources():
    filler = " ".join(["Filler sentence about unrelated background material."] * 80)
    evidence = "The seed lexicon consists of positive and negative predicates."
    record = {
        "id": "paper-1",
        "title": "A Paper",
        "abstract": filler,
        "full_text": {
            "section_name": ["Introduction", "Methods", "Results", "Appendix"],
            "paragraphs": [[filler], [filler + " " + evidence], [filler], [filler]],
        },
        "qas": {
            "question": ["What does the seed lexicon consist of?"],
            "question_id": ["q-1"],
            "answers": [
                [
                    {
                        "answer": [
                            {
                                "unanswerable": False,
                                "evidence": [evidence],
                                "extractive_spans": [],
                                "yes_no": None,
                                "free_form_answer": "predicates",
                            }
                        ]
                    }
                ]
            ],
        },
    }
    task = hf_record_to_task("qasper", record)
    assert task.expected_verdict is Verdict.ANSWERED
    assert 1 <= len(task.sources) <= 4
    assert all(len(s.text) <= 1800 for s in task.sources)
    supporting_texts = [
        s.text for s in task.sources if s.id in task.supporting_source_ids
    ]
    assert supporting_texts and evidence in supporting_texts[0]


# ------------------------------------------------------------ trap builder


def test_unanswerable_trap_drops_gold_and_keeps_distractors():
    task = make_task(
        texts=[
            "The alloy melting point is 1650 degrees Celsius.",
            "The alloy was used in a heat shield plate.",
        ],
        query="What is the exact melting point of the heat shield alloy?",
        supporting=["S1"],
    )
    trap = make_unanswerable_trap(
        task,
        [
            "A ceramic heat shield tile was tested in a plasma chamber.",
            "Unrelated cooking recipes for alloy-free steel pans.",
        ],
    )
    assert trap.expected_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert trap.supporting_source_ids == []
    texts = [s.text for s in trap.sources]
    assert "The alloy melting point is 1650 degrees Celsius." not in texts
    assert "The alloy was used in a heat shield plate." in texts
    assert trap.task_id.endswith("-unanswerable")


def test_partial_evidence_combines_queries_and_withholds_b():
    task_a = make_task(
        task_id="a",
        query="Why did the sensor fail?",
        texts=["The sensor failed after a mainboard short circuit."],
    )
    task_b = make_task(
        task_id="b",
        query="How much did the repair cost?",
        texts=["The repair cost 400 dollars."],
    )
    partial = make_partial_evidence_case(task_a, task_b)
    assert partial.expected_verdict is Verdict.PARTIALLY_ANSWERED
    assert "Why did the sensor fail?" in partial.query
    assert "How much did the repair cost?" in partial.query
    assert [s.text for s in partial.sources] == [
        "The sensor failed after a mainboard short circuit."
    ]
    assert partial.metadata["withheld_task_id"] == "b"


def test_contradiction_ids_survive_shuffle_and_padding():
    task = make_task(
        texts=[
            "The trial reported a cure rate of 82 percent.",
            "The trial enrolled 200 patients in total.",
        ],
        query="What cure rate did the trial report?",
        verdict="CONFLICTING_SOURCES",
        supporting=["S1"],
    )
    contradicted = make_contradiction_case(
        task, "The trial reported a cure rate of 64 percent."
    )
    assert contradicted.expected_verdict is Verdict.CONFLICTING_SOURCES
    assert contradicted.expected_conflicting_sources == ["S1", "S3"]
    assert contradicted.expected_contradiction_pairs == [["S1", "S3"]]

    shuffled = shuffle_and_pad_sources(
        contradicted,
        ["A completely unrelated note about hospital parking permits."],
        seed=7,
        max_distractors=1,
    )
    by_text = {s.text: s.id for s in shuffled.sources}
    sid_a = by_text["The trial reported a cure rate of 82 percent."]
    sid_b = by_text["The trial reported a cure rate of 64 percent."]
    assert set(shuffled.expected_conflicting_sources) == {sid_a, sid_b}
    assert shuffled.expected_contradiction_pairs[0] == [
        shuffled.expected_conflicting_sources[0],
        shuffled.expected_conflicting_sources[1],
    ]
    assert {sid_a, sid_b} <= set(shuffled.supporting_source_ids)
    assert len(shuffled.sources) == 4


def test_distractor_pool_excludes_overlong_documents():
    task = make_task(texts=["The trial reported a cure rate of 82 percent."])
    long_doc = "Cure rate background. " + ("Filler about hospitals. " * 300)
    assert len(long_doc) > 1800
    short_doc = "A short note about cure rate measurement methods."
    shuffled = shuffle_and_pad_sources(
        task, [long_doc, short_doc], seed=3, max_distractors=2
    )
    texts = [s.text for s in shuffled.sources]
    assert long_doc not in texts
    assert short_doc in texts


def test_prepare_corpus_enforces_max_prompt_tokens_and_parser_default():
    args = prepare_parser().parse_args([])
    assert args.max_prompt_tokens == 2800

    huge_sentence = " ".join(["Huge document sentence with many words inside it."] * 300)
    tasks = [
        make_task(
            task_id=f"small-{i}",
            query=f"What value was reported for case {i}?",
            texts=[f"Case {i} reported a value of {10 + i} units in the survey."],
        )
        for i in range(8)
    ] + [
        make_task(
            task_id=f"huge-{i}",
            query=f"What huge value was reported for case {i}?",
            texts=[huge_sentence],
        )
        for i in range(3)
    ]
    balanced = build_balanced_pool(
        tasks, seed=42, target_count=20, max_prompt_tokens=2800
    )
    assert len(balanced) == 20
    assert all(prompt_token_count(t) <= 2800 for t in balanced)
    counts = Counter(t.expected_verdict.value for t in balanced)
    assert counts == Counter(
        {
            "ANSWERED": 7,
            "PARTIALLY_ANSWERED": 4,
            "CONFLICTING_SOURCES": 5,
            "INSUFFICIENT_EVIDENCE": 4,
        }
    )


# ------------------------------------------------------------- distillation


class FakeTeacher:
    def __init__(self, outputs: list[str]):
        self.outputs = list(outputs)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages, *, temperature=0.0, max_tokens=2048):
        self.calls.append([dict(m) for m in messages])
        return self.outputs.pop(0)


FLAWED = perfect_output(make_task()).replace(" [S1].", ".")


def test_distill_accepts_valid_output(tmp_path):
    teacher = FakeTeacher([perfect_output(make_task())])
    summary = distill_tasks(
        [make_task()], teacher, tmp_path / "sft.jsonl", tmp_path / "rej.jsonl",
        repair_attempts=0,
    )
    assert summary == {"processed": 1, "accepted": 1, "rejected": 0, "skipped": 0}
    record = json.loads((tmp_path / "sft.jsonl").read_text(encoding="utf-8"))
    assert [m["role"] for m in record["messages"]] == ["system", "user", "assistant"]
    assert record["messages"][-1]["content"] == perfect_output(make_task())
    assert record["verification_report"]["passed"] is True
    assert (tmp_path / "rej.jsonl").read_text(encoding="utf-8") == ""


def test_distill_repairs_flawed_output_then_accepts(tmp_path):
    teacher = FakeTeacher([FLAWED, perfect_output(make_task())])
    summary = distill_tasks(
        [make_task()], teacher, tmp_path / "sft.jsonl", tmp_path / "rej.jsonl",
        repair_attempts=1,
    )
    assert summary["accepted"] == 1
    assert len(teacher.calls) == 2
    repair_text = teacher.calls[1][-1]["content"]
    assert "uncited_claim" in repair_text


def test_distill_routes_unfixable_to_rejected_with_failures(tmp_path):
    teacher = FakeTeacher([FLAWED, FLAWED])
    summary = distill_tasks(
        [make_task()], teacher, tmp_path / "sft.jsonl", tmp_path / "rej.jsonl",
        repair_attempts=1,
    )
    assert summary == {"processed": 1, "accepted": 0, "rejected": 1, "skipped": 0}
    record = json.loads((tmp_path / "rej.jsonl").read_text(encoding="utf-8"))
    assert record["raw_output"] == FLAWED
    assert record["failures"]
    assert record["verification_report"]["passed"] is False


def test_distill_resume_skips_processed_without_teacher_calls(tmp_path):
    out, rej = tmp_path / "sft.jsonl", tmp_path / "rej.jsonl"
    out.write_text(json.dumps({"task_id": "t1", "messages": []}) + "\n", encoding="utf-8")
    rej.write_text(json.dumps({"task_id": "t2"}) + "\n", encoding="utf-8")
    teacher = FakeTeacher([])
    summary = distill_tasks(
        [make_task("t1"), make_task("t2")], teacher, out, rej, resume=True
    )
    assert summary == {"processed": 0, "accepted": 0, "rejected": 0, "skipped": 2}
    assert teacher.calls == []


def test_distill_cli_with_injected_client(tmp_path):
    input_path = tmp_path / "tasks.jsonl"
    input_path.write_text(
        json.dumps(make_task().model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    teacher = FakeTeacher([perfect_output(make_task())])
    code = distill_main(
        [
            "--input", str(input_path),
            "--output", str(tmp_path / "sft.jsonl"),
            "--rejected-output", str(tmp_path / "rej.jsonl"),
            "--model", "fake-teacher",
        ],
        client=teacher,
    )
    assert code == 0
    assert len(teacher.calls) == 1


def test_distill_hf_backend_flag_parsing_and_lazy_imports():
    defaults = distill_parser().parse_args(["--input", "tasks.jsonl"])
    assert defaults.backend == "openai"
    assert defaults.load_in_4bit is False
    assert defaults.dtype == "float16"
    assert defaults.disable_thinking is True
    assert defaults.strip_think is False
    assert defaults.limit is None
    assert defaults.teacher_guidance is True

    explicit = distill_parser().parse_args(
        [
            "--input", "tasks.jsonl", "--backend", "hf", "--load-in-4bit",
            "--dtype", "bfloat16", "--no-disable-thinking",
            "--strip-think", "--limit", "25", "--concurrency", "4",
        ]
    )
    assert explicit.backend == "hf"
    assert explicit.load_in_4bit is True
    assert explicit.dtype == "bfloat16"
    assert explicit.disable_thinking is False
    assert explicit.strip_think is True
    assert explicit.limit == 25
    no_guidance = distill_parser().parse_args(
        ["--input", "tasks.jsonl", "--no-teacher-guidance"]
    )
    assert no_guidance.teacher_guidance is False

    root = Path(__file__).parent.parent
    result = subprocess.run(
        [
            sys.executable, "-c",
            "import sys; import data.distill_sft;"
            " print('torch' in sys.modules, 'transformers' in sys.modules)",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False False"


def test_distill_limit_and_strip_think(tmp_path):
    think_perfect = "<think>reasoning</think>\n" + perfect_output(make_task())
    teacher = FakeTeacher([think_perfect, think_perfect, think_perfect])
    summary = distill_tasks(
        [make_task("t1"), make_task("t2"), make_task("t3")],
        teacher,
        tmp_path / "sft.jsonl",
        tmp_path / "rej.jsonl",
        repair_attempts=0,
        strip_think=True,
        limit=2,
    )
    assert summary == {"processed": 2, "accepted": 2, "rejected": 0, "skipped": 0}
    assert len(teacher.calls) == 2
    saved = (tmp_path / "sft.jsonl").read_text(encoding="utf-8")
    assert "<think>" not in saved


def test_distill_hf_mocked_repair_with_strip_think(tmp_path):
    teacher = FakeTeacher(
        [
            "<think>draft</think>\n" + FLAWED,
            "<think>fixed</think>\n" + perfect_output(make_task()),
        ]
    )
    summary = distill_tasks(
        [make_task()],
        teacher,
        tmp_path / "sft.jsonl",
        tmp_path / "rej.jsonl",
        repair_attempts=1,
        strip_think=True,
    )
    assert summary["accepted"] == 1
    assert len(teacher.calls) == 2
    record = json.loads((tmp_path / "sft.jsonl").read_text(encoding="utf-8"))
    assert record["messages"][-1]["content"] == perfect_output(make_task())


def test_teacher_guidance_reaches_teacher_but_never_saved_sft(tmp_path):
    task = make_task()
    teacher = FakeTeacher([perfect_output(task)])
    summary = distill_tasks(
        [task],
        teacher,
        tmp_path / "sft.jsonl",
        tmp_path / "rej.jsonl",
        repair_attempts=0,
        teacher_guidance=True,
    )
    assert summary["accepted"] == 1
    teacher_user = teacher.calls[0][-1]["content"]
    assert "[TEACHER GUIDANCE — DO NOT MENTION IN OUTPUT]" in teacher_user
    assert "expected_verdict: ANSWERED" in teacher_user
    assert "supporting_source_ids: ['S1']" in teacher_user
    assert "expected_contradiction_pairs:" in teacher_user

    record = json.loads((tmp_path / "sft.jsonl").read_text(encoding="utf-8"))
    saved_dump = json.dumps(record["messages"])
    assert "TEACHER GUIDANCE" not in saved_dump
    assert "expected_verdict:" not in saved_dump
    clean = build_messages(task.query, list(task.sources))
    assert record["messages"][:2] == clean


def test_teacher_guidance_disabled_sends_clean_prompt(tmp_path):
    task = make_task()
    teacher = FakeTeacher([perfect_output(task)])
    distill_tasks(
        [task],
        teacher,
        tmp_path / "sft.jsonl",
        tmp_path / "rej.jsonl",
        repair_attempts=0,
        teacher_guidance=False,
    )
    clean = build_messages(task.query, list(task.sources))
    assert teacher.calls[0] == clean


def test_teacher_guidance_conflict_template_and_no_framing():
    task = make_task(
        verdict="CONFLICTING_SOURCES",
        texts=[
            "The trial reported a cure rate of 82 percent.",
            "The trial reported a cure rate of 64 percent.",
        ],
        supporting=["S1", "S2"],
        conflicting=["S1", "S2"],
    )
    clean, teacher = distill_module.build_teacher_messages(task)
    teacher_user = teacher[-1]["content"]
    assert "Do NOT write uncited framing or intro sentences" in teacher_user
    assert "- [S1] vs [S2]:" in teacher_user
    assert "verify that the EXACT source you cite" in teacher_user
    assert "TEACHER GUIDANCE" not in clean[-1]["content"]


class FakeBatchTeacher:
    def __init__(self, batches: list[list[str]]):
        self.batches = list(batches)
        self.batch_sizes: list[int] = []

    def generate_batch(self, messages_list, *, temperature=0.0, max_tokens=2048):
        self.batch_sizes.append(len(messages_list))
        return self.batches.pop(0)


def test_distill_batch_generation_and_batched_repair(tmp_path):
    perfect = perfect_output(make_task())
    teacher = FakeBatchTeacher([[perfect, perfect], [perfect, perfect]])
    tasks = [make_task(f"t{i}") for i in range(1, 5)]
    summary = distill_tasks(
        tasks,
        teacher,
        tmp_path / "sft.jsonl",
        tmp_path / "rej.jsonl",
        repair_attempts=0,
        batch_size=2,
    )
    assert summary["accepted"] == 4
    assert teacher.batch_sizes == [2, 2]

    repair_teacher = FakeBatchTeacher([[FLAWED, perfect], [perfect]])
    summary2 = distill_tasks(
        [make_task("t1"), make_task("t2")],
        repair_teacher,
        tmp_path / "sft2.jsonl",
        tmp_path / "rej2.jsonl",
        repair_attempts=1,
        batch_size=2,
    )
    assert summary2["accepted"] == 2
    assert repair_teacher.batch_sizes == [2, 1]


def test_distill_sharding_slices_deterministically(tmp_path):
    tasks = [make_task(f"t{i}") for i in range(1, 7)]
    teacher = FakeTeacher([perfect_output(make_task())] * 3)
    summary = distill_tasks(
        tasks,
        teacher,
        tmp_path / "sft.jsonl",
        tmp_path / "rej.jsonl",
        repair_attempts=0,
        shard_index=1,
        num_shards=2,
    )
    assert summary["processed"] == 3
    saved_ids = [
        json.loads(line)["task_id"]
        for line in (tmp_path / "sft.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert saved_ids == ["t2", "t4", "t6"]

    # --limit applies after shard slicing.
    teacher2 = FakeTeacher([perfect_output(make_task())])
    summary2 = distill_tasks(
        tasks,
        teacher2,
        tmp_path / "sft2.jsonl",
        tmp_path / "rej2.jsonl",
        repair_attempts=0,
        shard_index=1,
        num_shards=2,
        limit=1,
    )
    assert summary2["processed"] == 1
    saved2 = json.loads((tmp_path / "sft2.jsonl").read_text(encoding="utf-8"))
    assert saved2["task_id"] == "t2"


def test_distill_parser_batch_shard_device_defaults():
    defaults = distill_parser().parse_args(["--input", "tasks.jsonl"])
    assert defaults.batch_size == 1
    assert defaults.device_map == "auto"
    assert defaults.shard_index == 0
    assert defaults.num_shards == 1


def test_distill_main_hf_forces_concurrency_and_uses_factory(tmp_path, monkeypatch):
    input_path = tmp_path / "tasks.jsonl"
    input_path.write_text(
        json.dumps(make_task().model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    factory_calls: dict[str, object] = {}

    def fake_factory(model_id, **kwargs):
        factory_calls["model_id"] = model_id
        factory_calls.update(kwargs)
        return FakeTeacher([perfect_output(make_task())])

    captured: dict[str, object] = {}

    def fake_distill(tasks, client, output, rejected, **kwargs):
        captured.update(kwargs)
        return {"processed": 1, "accepted": 1, "rejected": 0, "skipped": 0}

    monkeypatch.setattr(distill_module, "create_hf_client", fake_factory)
    monkeypatch.setattr(distill_module, "distill_tasks", fake_distill)
    code = distill_main(
        [
            "--input", str(input_path),
            "--output", str(tmp_path / "sft.jsonl"),
            "--rejected-output", str(tmp_path / "rej.jsonl"),
            "--backend", "hf", "--model", "Qwen/Qwen3.5-32B",
            "--load-in-4bit", "--dtype", "bfloat16",
            "--no-disable-thinking", "--strip-think", "--limit", "25",
            "--concurrency", "4",
        ]
    )
    assert code == 0
    assert factory_calls["model_id"] == "Qwen/Qwen3.5-32B"
    assert factory_calls["load_in_4bit"] is True
    assert factory_calls["dtype"] == "bfloat16"
    assert factory_calls["disable_thinking"] is False
    assert captured["concurrency"] == 1
    assert captured["strip_think"] is True
    assert captured["limit"] == 25


def test_urllib_client_parses_openai_response(monkeypatch):
    captured = {}

    class FakeResponse:
        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": "hello teacher"}}]}
            ).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data.decode())
        return FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = UrllibChatClient("http://localhost:11434/v1", model="fake")
    assert client.complete([{"role": "user", "content": "hi"}]) == "hello teacher"
    assert captured["url"].endswith("/chat/completions")
    assert captured["payload"]["model"] == "fake"


# ------------------------------------------------------------------ splits


def test_union_find_keeps_shared_doc_tasks_in_one_split(tmp_path):
    shared = "Shared evidence text about rivers."
    task_a = make_task("a", "Query alpha?", [shared, "Alpha unique evidence."])
    task_b = make_task("b", "Query beta?", ["Beta unique evidence.", shared])
    task_c = make_task("c", "Query gamma?", ["Gamma unique evidence."])
    out_dir = tmp_path / "splits"
    build_splits([], [task_a, task_b, task_c], out_dir, seed=42)
    locations = {}
    for name in ("train_sft", "val_sft", "train_grpo", "benchmark_test"):
        for line in (out_dir / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                locations[json.loads(line)["task_id"]] = name
    assert locations["a"] == locations["b"]


def test_tasks_only_input_lands_in_grpo_or_benchmark(tmp_path):
    tasks = [
        make_task(f"t{i}", f"Unique question {i}?", [f"Evidence {i} about topic {i}."])
        for i in range(6)
    ]
    out_dir = tmp_path / "splits"
    summary = build_splits([], tasks, out_dir, seed=42)
    assert summary["counts"]["train_sft"] == 0
    assert summary["counts"]["val_sft"] == 0
    total = summary["counts"]["train_grpo"] + summary["counts"]["benchmark_test"]
    assert total == 6


def test_union_find_keeps_shared_query_tasks_in_one_split():
    from data.build_splits import assign_components

    task_a = make_task("a", "Same question?", ["Evidence one."])
    task_b = make_task("b", "same question", ["Evidence two."])
    assignment = assign_components({"a": task_a, "b": task_b}, seed=1)
    assert assignment["a"] == assignment["b"]


# ------------------------------------------------------------------- audit


def _assistant_for(task: ResearchTask, n: int) -> str:
    quotes = "\n".join(
        f'- [S{j}] "source{j} states alpha{n} beta{j}"' for j in (1, 2, 3)
    )
    if task.expected_verdict is Verdict.INSUFFICIENT_EVIDENCE:
        synthesis = f"The sources do not answer case {n} [S1][S2][S3]."
        contradictions = "None."
        missing = f"- The answer for case {n} is missing from the sources."
    else:
        synthesis = " ".join(
            f"Alpha{n} beta{j} is reported for case {n} [S{j}]." for j in (1, 2, 3)
        )
        contradictions = (
            "- [S1] vs [S2]: the reported values for case differ"
            if task.expected_verdict is Verdict.CONFLICTING_SOURCES
            else "None."
        )
        missing = (
            f"- A detail for case {n} is missing."
            if task.expected_verdict is Verdict.PARTIALLY_ANSWERED
            else "None."
        )
    return (
        f"## Verdict\n{task.expected_verdict.value}\n\n"
        f"## Synthesis\n{synthesis}\n\n"
        f"## Evidence\n{quotes}\n\n"
        f"## Contradictions\n{contradictions}\n\n"
        f"## Missing Evidence\n{missing}\n"
    )


def _build_clean_dataset(tmp_path: Path) -> Path:
    verdict_cycle = [
        "ANSWERED",
        "PARTIALLY_ANSWERED",
        "CONFLICTING_SOURCES",
        "INSUFFICIENT_EVIDENCE",
    ]
    tasks: list[ResearchTask] = []
    sft_records: list[dict[str, object]] = []
    for n in range(40):
        verdict = verdict_cycle[n % 4]
        texts = [
            f"Task{n} source{j} states alpha{n} beta{j} gamma unique{n}{j} delta."
            for j in (1, 2, 3)
        ]
        task = make_task(
            task_id=f"case-{n}",
            query=f"What is reported for case {n}?",
            texts=texts,
            verdict=verdict,
            supporting=["S1", "S2", "S3"],
            conflicting=["S1", "S2"] if verdict == "CONFLICTING_SOURCES" else [],
        )
        tasks.append(task)
        sft_records.append(
            {
                "task_id": task.task_id,
                "messages": [
                    *build_messages(task.query, list(task.sources)),
                    {"role": "assistant", "content": _assistant_for(task, n)},
                ],
                "task": task.model_dump(mode="json"),
            }
        )
    out_dir = tmp_path / "splits"
    build_splits(sft_records, tasks, out_dir, seed=42)
    return out_dir


def _read_records(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_records(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )


def test_audit_passes_on_clean_built_dataset(tmp_path):
    out_dir = _build_clean_dataset(tmp_path)
    report_out = tmp_path / "audit_report.json"
    code = audit_main(
        ["--data-dir", str(out_dir), "--max-tokens", "4096",
         "--report-out", str(report_out)]
    )
    assert code == 0
    report, passed = audit_dataset(out_dir)
    assert passed is True
    assert report["token_estimator"] in ("chars//4", "tiktoken:cl100k_base")
    assert report_out.exists()
    assert (tmp_path / "audit_report.md").exists()


def test_audit_fails_on_cross_split_leakage(tmp_path):
    out_dir = _build_clean_dataset(tmp_path)
    train = _read_records(out_dir / "train_sft.jsonl")
    bench = _read_records(out_dir / "benchmark_test.jsonl")
    bench.append(train[0])
    _write_records(out_dir / "benchmark_test.jsonl", bench)
    report, passed = audit_dataset(out_dir)
    assert passed is False
    assert report["gates"]["zero_leakage"]["passed"] is False  # type: ignore[index]
    code = audit_main(["--data-dir", str(out_dir)])
    assert code != 0


def test_audit_fails_on_tampered_sft_response(tmp_path):
    out_dir = _build_clean_dataset(tmp_path)
    train = _read_records(out_dir / "train_sft.jsonl")
    original = train[0]["messages"][-1]["content"]
    train[0]["messages"][-1]["content"] = original.replace("[S1]", "[S99]", 1)
    _write_records(out_dir / "train_sft.jsonl", train)
    report, passed = audit_dataset(out_dir)
    assert passed is False
    assert report["gates"]["sft_reverification"]["passed"] is False  # type: ignore[index]
    assert audit_main(["--data-dir", str(out_dir)]) != 0


def test_audit_fails_on_overlength_example(tmp_path):
    out_dir = _build_clean_dataset(tmp_path)
    bench = _read_records(out_dir / "benchmark_test.jsonl")
    huge = make_task(
        "huge-case",
        "A unique huge query?",
        ["word " * 5000],
        verdict="ANSWERED",
    )
    bench.append({"task_id": "huge-case", "task": huge.model_dump(mode="json")})
    _write_records(out_dir / "benchmark_test.jsonl", bench)
    report, passed = audit_dataset(out_dir, max_tokens=100)
    assert passed is False
    assert report["gates"]["token_lengths"]["passed"] is False  # type: ignore[index]
    code = audit_main(
        ["--data-dir", str(out_dir), "--max-tokens", "100",
         "--report-out", str(tmp_path / "r.json")]
    )
    assert code != 0


def test_audit_cli_default_report_location(tmp_path):
    out_dir = _build_clean_dataset(tmp_path)
    assert audit_main(["--data-dir", str(out_dir)]) == 0
    assert (out_dir / "audit_report.json").exists()
    assert (out_dir / "audit_report.md").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
