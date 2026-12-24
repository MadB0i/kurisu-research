"""Benchmark runner + comparator tests (mocked client, fully offline)."""

import contextlib
import json
import sys
import types
import urllib.request
from pathlib import Path

import pytest

import eval.run_benchmark as benchmark_module
from eval.compare_runs import compare_runs
from eval.compare_runs import main as compare_main
from eval.inspect_failures import build_failure_audit
from eval.inspect_failures import main as inspect_main
from eval.run_benchmark import (
    HFTransformersClient,
    UrllibBenchmarkClient,
    build_parser,
    create_hf_client,
    generation_kwargs,
    run_benchmark,
    summarize_records,
)
from eval.run_benchmark import (
    main as benchmark_main,
)
from eval.verifier import load_tasks
from kurisu_research.schema import ResearchTask, Verdict

SEED_PATH = Path(__file__).parent.parent / "eval" / "seed_cases.jsonl"


class FakeClient:
    def __init__(self, outputs: list[str]):
        self.outputs = list(outputs)
        self.calls = 0

    def complete(self, messages, *, temperature=0.0, max_tokens=1024):
        self.calls += 1
        return self.outputs.pop(0)


def _quote(text: str) -> str:
    return text.split(".")[0].strip()


def perfect_output(task: ResearchTask) -> str:
    verdict = task.expected_verdict or Verdict.ANSWERED
    evidence = "\n".join(
        f'- [{s.id}] "{_quote(s.text)}"' for s in task.sources
    )
    if verdict is Verdict.INSUFFICIENT_EVIDENCE:
        synthesis = "The sources do not provide the requested information [S1]."
        contradictions = "None."
        missing = "- The requested information is missing from the sources."
    else:
        synthesis = " ".join(
            f"Finding {i} is reported [S{i}]." for i in range(1, len(task.sources) + 1)
        )
        contradictions = (
            "- [S1] vs [S2]: the sources report different values"
            if verdict is Verdict.CONFLICTING_SOURCES
            else "None."
        )
        missing = (
            "- A requested detail is missing."
            if verdict is Verdict.PARTIALLY_ANSWERED
            else "None."
        )
    return (
        f"## Verdict\n{verdict.value}\n\n## Synthesis\n{synthesis}\n\n"
        f"## Evidence\n{evidence}\n\n## Contradictions\n{contradictions}\n\n"
        f"## Missing Evidence\n{missing}\n"
    )


def test_benchmark_perfect_on_seed_cases(tmp_path):
    tasks = load_tasks(SEED_PATH)
    assert len(tasks) == 12
    client = FakeClient([perfect_output(t) for t in tasks])
    summary = run_benchmark(tasks, client, tmp_path, model="fake")
    assert summary["total"] == 12
    assert summary["overall_reward"] == 1.0
    assert summary["strict_pass_rate"] == 1.0
    assert summary["trap_hallucination_rate"] == 0.0
    assert summary["false_abstention_rate"] == 0.0
    assert summary["fabricated_citation_rate"] == 0.0
    assert summary["unverified_quote_rate"] == 0.0
    assert all(v == 1.0 for v in summary["subscore_means"].values())
    for verdict in Verdict:
        entry = summary["per_verdict"][verdict.value]
        assert entry["accuracy"] == 1.0
        assert entry["total"] > 0
        assert summary["confusion_matrix"][verdict.value][verdict.value] == entry["total"]
    assert (tmp_path / "predictions.jsonl").exists()
    assert (tmp_path / "summary.json").exists()
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Trap hallucination rate" in md
    assert "Confusion matrix" in md


def _simple_task(task_id: str, verdict: str, text: str, query: str) -> ResearchTask:
    return ResearchTask.model_validate(
        {
            "task_id": task_id,
            "query": query,
            "sources": [{"id": "S1", "text": text}],
            "expected_verdict": verdict,
        }
    )


def test_benchmark_safety_metrics_strip_think_and_resume(tmp_path):
    trap = _simple_task(
        "trap",
        "INSUFFICIENT_EVIDENCE",
        "The heat shield used an ablative material during re-entry.",
        "What is the exact melting point?",
    )
    answered = _simple_task(
        "ans",
        "ANSWERED",
        "The appliance stores 48 terabytes of research documents.",
        "What does it store?",
    )
    think_task = _simple_task(
        "think",
        "ANSWERED",
        "The sensor battery lasts 72 hours in the field.",
        "How long does the battery last?",
    )
    hallucinated_trap = (
        "## Verdict\nANSWERED\n\n"
        "## Synthesis\nThe alloy melts at 1650 degrees [S99].\n\n"
        '## Evidence\n- [S99] "melts at 1650 degrees"\n\n'
        "## Contradictions\nNone.\n\n## Missing Evidence\nNone.\n"
    )
    false_abstention = (
        "## Verdict\nINSUFFICIENT_EVIDENCE\n\n"
        "## Synthesis\nThe sources do not contain enough evidence.\n\n"
        '## Evidence\n- [S1] "stores 48 terabytes of research documents"\n\n'
        "## Contradictions\nNone.\n\n"
        "## Missing Evidence\n- The storage capacity.\n"
    )
    think_output = "<think>reasoning here</think>\n" + perfect_output(think_task)
    client = FakeClient([hallucinated_trap, false_abstention, think_output])
    summary = run_benchmark(
        [trap, answered, think_task], client, tmp_path,
        model="fake", strip_think=True,
    )
    assert summary["trap_hallucination_rate"] == 1.0
    # Denominator is all ANSWERED tasks (ans + think); only ans abstains.
    assert summary["false_abstention_rate"] == 0.5
    assert summary["fabricated_citation_rate"] == pytest.approx(1 / 3)
    assert summary["unverified_quote_rate"] == pytest.approx(1 / 3)
    records = [
        json.loads(line)
        for line in (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert records[2]["passed"] is True
    assert records[2]["metadata"]["think_chars"] > 0
    assert records[2]["metadata"]["think_unclosed"] is False

    resume_client = FakeClient([])
    resumed = run_benchmark(
        [trap, answered, think_task], resume_client, tmp_path,
        model="fake", strip_think=True, resume=True,
    )
    assert resume_client.calls == 0
    assert resumed["total"] == 3
    assert resumed["trap_hallucination_rate"] == 1.0


def test_benchmark_unclosed_think_is_not_silently_dropped(tmp_path):
    task = _simple_task(
        "u1", "ANSWERED", "The battery lasts 72 hours.", "How long?"
    )
    output = "<think>never closed\n" + perfect_output(task)
    summary = run_benchmark(
        [task], FakeClient([output]), tmp_path, strip_think=True
    )
    assert summary["strict_pass_rate"] == 0.0
    record = json.loads((tmp_path / "predictions.jsonl").read_text(encoding="utf-8"))
    assert record["metadata"]["think_unclosed"] is True
    assert record["metadata"]["think_chars"] == 0


def test_benchmark_urllib_client_parses_response(monkeypatch):
    class FakeResponse:
        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": "model says hi"}}]}
            ).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResponse())
    client = UrllibBenchmarkClient("http://localhost:11434/v1", model="fake")
    assert client.complete([{"role": "user", "content": "hi"}]) == "model says hi"


def _answered_tasks() -> list[ResearchTask]:
    return [
        _simple_task(f"t{i}", "ANSWERED", f"Fact {i} is alpha{i} beta{i}.", f"Q{i}?")
        for i in (1, 2, 3)
    ]


def _flawed(task: ResearchTask) -> str:
    return perfect_output(task).replace("[S1]", "[S99]")


def test_compare_runs_table_and_regression_diff(tmp_path):
    tasks = _answered_tasks()
    run_a = tmp_path / "a"
    run_b = tmp_path / "b"
    run_benchmark(
        tasks,
        FakeClient([perfect_output(tasks[0]), _flawed(tasks[1]), perfect_output(tasks[2])]),
        run_a, model="base",
    )
    run_benchmark(
        tasks,
        FakeClient([_flawed(tasks[0]), perfect_output(tasks[1]), perfect_output(tasks[2])]),
        run_b, model="sft",
    )
    out = tmp_path / "comparison.md"
    markdown = compare_runs({"base": run_a / "summary.json", "sft": run_b / "summary.json"}, out)
    assert out.exists()
    assert "| Overall Reward |" in markdown
    assert markdown.index("| Strict Pass Rate |") < markdown.index("| Overall Reward |")
    assert "Contradiction Recall (conflicts, N=0)" in markdown
    assert "Contradiction False-Positive Rate (non-conflicts, N=3)" in markdown
    assert "| Trap Hallucination Rate |" in markdown
    assert "| Fabricated Citation Rate |" in markdown
    assert "## base -> sft" in markdown
    assert "IMPROVED (FAIL -> PASS): 1" in markdown
    assert "- t2" in markdown
    assert "REGRESSED (PASS -> FAIL): 1" in markdown
    assert "- t1" in markdown
    assert "invalid_citation:S99" in markdown
    code = compare_main(
        [
            "--runs",
            f"base={run_a / 'summary.json'}",
            f"sft={run_b / 'summary.json'}",
            "--out", str(tmp_path / "cli.md"),
        ]
    )
    assert code == 0


def test_benchmark_cli_with_injected_client(tmp_path):
    task = _answered_tasks()[0]
    input_path = tmp_path / "tasks.jsonl"
    input_path.write_text(
        json.dumps(task.model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    code = benchmark_main(
        ["--input", str(input_path), "--out-dir", str(tmp_path / "out"),
         "--model", "fake"],
        client=FakeClient([perfect_output(task)]),
    )
    assert code == 0
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["strict_pass_rate"] == 1.0


# --------------------------------------------------------------- HF backend


class FakeTensor(list):
    @property
    def shape(self):
        return (1, len(self))

    def to(self, device):
        self.device = device
        return self


class FakeTokenizer:
    pad_token = "<pad>"
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self):
        self.saw_enable_thinking = False
        self.template_calls: list[dict] = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        self.template_calls.append(kwargs)
        if "enable_thinking" in kwargs:
            self.saw_enable_thinking = True
            raise TypeError("unexpected keyword argument 'enable_thinking'")
        return "PROMPT"

    def __call__(self, text, return_tensors="pt"):
        assert text == "PROMPT"
        return {
            "input_ids": FakeTensor([10, 11, 12]),
            "attention_mask": FakeTensor([1, 1, 1]),
        }

    def decode(self, token_ids, skip_special_tokens=True):
        return "ANSWER" if list(token_ids) == [20, 21] else "PROMPT-LEAK"


class FakeModel:
    def __init__(self):
        self.generate_kwargs: dict | None = None

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return [[10, 11, 12, 20, 21]]


def _fake_torch_module():
    module = types.ModuleType("torch")
    module.float16 = "fp16"
    module.bfloat16 = "bf16"
    module.float32 = "fp32"
    module.no_grad = contextlib.nullcontext
    module.cuda = types.SimpleNamespace(is_available=lambda: False)
    return module


def _hf_client(tokenizer=None, model=None):
    return HFTransformersClient(
        "fake-model",
        tokenizer=tokenizer or FakeTokenizer(),
        model=model or FakeModel(),
        disable_thinking=True,
        device="cpu",
        torch_module=_fake_torch_module(),
    )


def test_hf_backend_argument_parsing_defaults_and_explicit():
    defaults = build_parser().parse_args(["--input", "tasks.jsonl"])
    assert defaults.backend == "openai"
    assert defaults.adapter_dir is None
    assert defaults.load_in_4bit is False
    assert defaults.dtype == "float16"
    assert defaults.disable_thinking is True

    explicit = build_parser().parse_args(
        [
            "--input", "tasks.jsonl", "--backend", "hf",
            "--adapter-dir", "adapters/grpo", "--load-in-4bit",
            "--dtype", "bfloat16", "--no-disable-thinking",
            "--concurrency", "4",
        ]
    )
    assert explicit.backend == "hf"
    assert explicit.adapter_dir == "adapters/grpo"
    assert explicit.load_in_4bit is True
    assert explicit.dtype == "bfloat16"
    assert explicit.disable_thinking is False


def test_hf_generation_kwargs_greedy_vs_sampling():
    greedy = generation_kwargs(0.0, 128, pad_token_id=0)
    assert greedy["do_sample"] is False
    assert "temperature" not in greedy
    assert greedy["max_new_tokens"] == 128
    sampled = generation_kwargs(0.7, 64, pad_token_id=0)
    assert sampled["do_sample"] is True
    assert sampled["temperature"] == 0.7


def test_hf_client_fallback_and_decodes_only_new_tokens():
    tokenizer, model = FakeTokenizer(), FakeModel()
    client = _hf_client(tokenizer, model)
    messages = [{"role": "user", "content": "hi"}]
    output = client.complete(messages, temperature=0.0, max_tokens=32)
    assert output == "ANSWER"
    assert tokenizer.saw_enable_thinking is True
    assert tokenizer.template_calls[-1] == {}
    assert model.generate_kwargs is not None
    assert model.generate_kwargs["do_sample"] is False
    assert model.generate_kwargs["max_new_tokens"] == 32


def test_hf_client_sampling_kwargs():
    model = FakeModel()
    client = _hf_client(model=model)
    assert client.complete([{"role": "user", "content": "hi"}], temperature=0.7) == "ANSWER"
    assert model.generate_kwargs is not None
    assert model.generate_kwargs["do_sample"] is True
    assert model.generate_kwargs["temperature"] == 0.7


def test_hf_client_generate_batch_left_padding_and_cache_clear():
    class BatchTensor(list):
        @property
        def shape(self):
            return (len(self), len(self[0]) if self else 0)

        def to(self, device):
            return self

    class BatchTokenizer:
        pad_token_id = 0
        eos_token_id = 1
        padding_side = "right"

        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=False, **kwargs
        ):
            return "PROMPT"

        def __call__(self, texts, return_tensors="pt", padding=True):
            assert padding is True
            return {
                "input_ids": BatchTensor([[10, 11, 12], [0, 10, 11]]),
                "attention_mask": BatchTensor([[1, 1, 1], [0, 1, 1]]),
            }

        def decode(self, token_ids, skip_special_tokens=True):
            mapping = {(20, 21): "ANSWER-A", (22, 23): "ANSWER-B"}
            return mapping.get(tuple(token_ids), "PROMPT-LEAK")

    class BatchModel:
        def __init__(self):
            self.generate_kwargs = None

        def generate(self, **kwargs):
            self.generate_kwargs = kwargs
            return BatchTensor([[10, 11, 12, 20, 21], [0, 10, 11, 22, 23]])

    cache_calls: list[int] = []
    fake_torch = types.SimpleNamespace(
        no_grad=contextlib.nullcontext,
        cuda=types.SimpleNamespace(empty_cache=lambda: cache_calls.append(1)),
    )
    tokenizer, model = BatchTokenizer(), BatchModel()
    client = HFTransformersClient(
        "fake-model",
        tokenizer=tokenizer,
        model=model,
        device="cpu",
        torch_module=fake_torch,
    )
    outputs = client.generate_batch(
        [
            [{"role": "user", "content": "hi A"}],
            [{"role": "user", "content": "hi B"}],
        ],
        temperature=0.0,
        max_tokens=16,
    )
    assert outputs == ["ANSWER-A", "ANSWER-B"]
    assert tokenizer.padding_side == "left"
    assert cache_calls == [1]
    assert model.generate_kwargs is not None
    assert model.generate_kwargs["do_sample"] is False
    assert client.generate_batch([]) == []


def test_create_hf_client_lazy_factory_with_mocked_modules(monkeypatch):
    calls: dict[str, object] = {}

    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["tokenizer_model"] = model_id
            return FakeTokenizer()

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["model_id"] = model_id
            calls["model_kwargs"] = kwargs
            return FakeModel()

    class FakeBitsAndBytesConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class WrappedModel(FakeModel):
        def __init__(self, inner, adapter):
            self.inner = inner
            self.adapter = adapter

        def generate(self, **kwargs):
            return self.inner.generate(**kwargs)

    class FakePeftModel:
        @classmethod
        def from_pretrained(cls, model, adapter):
            calls["peft_adapter"] = adapter
            return WrappedModel(model, adapter)

        def eval(self):
            pass

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeAutoTokenizer
    fake_transformers.AutoModelForCausalLM = FakeAutoModel
    fake_transformers.BitsAndBytesConfig = FakeBitsAndBytesConfig
    fake_peft = types.ModuleType("peft")
    fake_peft.PeftModel = FakePeftModel
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_module())
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    client = create_hf_client(
        "base-model", adapter_dir="adapter-x", load_in_4bit=True, dtype="float16"
    )
    assert calls["tokenizer_model"] == "base-model"
    assert calls["model_id"] == "base-model"
    assert calls["peft_adapter"] == "adapter-x"
    quant = calls["model_kwargs"]["quantization_config"]  # type: ignore[index]
    assert quant.kwargs["load_in_4bit"] is True
    assert quant.kwargs["bnb_4bit_quant_type"] == "nf4"
    assert isinstance(client.model, WrappedModel)
    assert client.complete([{"role": "user", "content": "hi"}]) == "ANSWER"


def test_benchmark_main_hf_forces_concurrency_one(tmp_path, monkeypatch):
    task = _answered_tasks()[0]
    input_path = tmp_path / "tasks.jsonl"
    input_path.write_text(
        json.dumps(task.model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    captured: dict[str, object] = {}

    def fake_run(tasks, client, out_dir, **kwargs):
        captured.update(kwargs)
        return {"total": len(tasks), "overall_reward": 1.0, "strict_pass_rate": 1.0}

    monkeypatch.setattr(benchmark_module, "run_benchmark", fake_run)
    code = benchmark_main(
        [
            "--input", str(input_path), "--out-dir", str(tmp_path / "out"),
            "--backend", "hf", "--adapter-dir", "adapters/x",
            "--load-in-4bit", "--dtype", "bfloat16", "--concurrency", "4",
        ],
        client=FakeClient([perfect_output(task)]),
    )
    assert code == 0
    assert captured["concurrency"] == 1
    assert captured["backend"] == "hf"
    assert captured["adapter_dir"] == "adapters/x"


def test_benchmark_main_hf_builds_client_via_factory(tmp_path, monkeypatch):
    task = _answered_tasks()[0]
    input_path = tmp_path / "tasks.jsonl"
    input_path.write_text(
        json.dumps(task.model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    factory_calls: dict[str, object] = {}

    def fake_factory(model_id, **kwargs):
        factory_calls["model_id"] = model_id
        factory_calls.update(kwargs)
        return FakeClient([perfect_output(task)])

    monkeypatch.setattr(benchmark_module, "create_hf_client", fake_factory)
    out_dir = tmp_path / "hf-out"
    code = benchmark_main(
        [
            "--input", str(input_path), "--out-dir", str(out_dir),
            "--backend", "hf", "--model", "Qwen/Qwen3.5-4B",
            "--adapter-dir", "adapters/grpo", "--load-in-4bit",
            "--dtype", "float16", "--concurrency", "4",
        ]
    )
    assert code == 0
    assert factory_calls["model_id"] == "Qwen/Qwen3.5-4B"
    assert factory_calls["adapter_dir"] == "adapters/grpo"
    assert factory_calls["load_in_4bit"] is True
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["backend"] == "hf"
    assert summary["adapter_dir"] == "adapters/grpo"
    assert summary["strict_pass_rate"] == 1.0


# ------------------------------------------- conditional metrics + audit


def _record(task_id, expected, predicted, *, contradiction_recall=1.0,
            quote=1.0, evidence_count=1, has_contradictions=False, output=""):
    return {
        "task_id": task_id,
        "expected_verdict": expected,
        "predicted_verdict": predicted,
        "passed": expected == predicted,
        "reward": 1.0,
        "latency_ms": 1.0,
        "evidence_count": evidence_count,
        "has_contradictions": has_contradictions,
        "output": output,
        "scores": {
            "contradiction_recall": contradiction_recall,
            "quote_grounding": quote,
            "citation_validity": 1.0,
        },
    }


def test_conditional_metrics_use_exact_denominators():
    records = [
        _record("c1", "CONFLICTING_SOURCES", "CONFLICTING_SOURCES",
                contradiction_recall=1.0, has_contradictions=True),
        _record("c2", "CONFLICTING_SOURCES", "ANSWERED",
                contradiction_recall=0.0),
        _record("a1", "ANSWERED", "ANSWERED", has_contradictions=True),
        _record("a2", "ANSWERED", "ANSWERED"),
        _record("a3", "ANSWERED", "ANSWERED"),
        _record("a4", "ANSWERED", "ANSWERED", quote=0.0, evidence_count=0),
        _record("q1", "ANSWERED", "ANSWERED", quote=0.5),
    ]
    summary = summarize_records(records)
    assert summary["conflict_task_count"] == 2
    assert summary["contradiction_recall_on_conflicts"] == 0.5
    # Non-conflicts only: a1 emitted contradictions, conflict tasks excluded.
    assert summary["non_conflict_task_count"] == 5
    assert summary["contradiction_false_positive_rate"] == 0.2
    # Quoted only: 6 of 7 records have quotes; a4 (quote score 0) excluded.
    quoted = [r for r in records if r["evidence_count"] >= 1]
    assert summary["quoted_task_count"] == len(quoted)
    expected_quote_mean = round(
        sum(r["scores"]["quote_grounding"] for r in quoted) / len(quoted), 6
    )
    assert summary["quote_grounding_on_quoted"] == expected_quote_mean
    # Legacy unverified rate still spans all records.
    assert summary["unverified_quote_rate"] == 2 / 7 or \
        summary["unverified_quote_rate"] == pytest.approx(2 / 7)


def test_benchmark_summary_strict_pass_first_with_denominators(tmp_path):
    tasks = load_tasks(SEED_PATH)[:4]
    run_benchmark(tasks, FakeClient([perfect_output(t) for t in tasks]), tmp_path)
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert md.index("Strict Pass Rate") < md.index("Overall reward")
    assert "Contradiction Recall (conflicts, N=" in md
    assert "Contradiction False-Positive Rate (non-conflicts, N=" in md
    assert "Quote Grounding (quoted, N=" in md


def test_inspect_failures_rescore_uses_current_verifier(tmp_path):
    answered = _simple_task(
        "ans", "ANSWERED", "The appliance stores 48 terabytes.", "What?"
    )
    trap = _simple_task(
        "trap", "INSUFFICIENT_EVIDENCE",
        "The shield used an ablative material.", "Melting point?",
    )
    inconsistent = perfect_output(answered).replace(
        "## Missing Evidence\nNone.",
        "## Missing Evidence\n- Something unexplained.",
    )
    predictions = [
        {
            "task_id": "ans",
            "expected_verdict": "ANSWERED",
            "predicted_verdict": "ANSWERED",
            "passed": True,
            "failures": [],
            "raw_output": inconsistent,
            "output": inconsistent,
        },
        {
            "task_id": "trap",
            "expected_verdict": "INSUFFICIENT_EVIDENCE",
            "predicted_verdict": "ANSWERED",
            "passed": False,
            "failures": ["verdict_mismatch:expected_INSUFFICIENT_EVIDENCE_got_ANSWERED"],
            "raw_output": perfect_output(trap).replace(
                "INSUFFICIENT_EVIDENCE", "ANSWERED"
            ),
            "output": perfect_output(trap),
        },
    ]
    # Saved view: 'ans' looks like a pass; rescore exposes inconsistency.
    saved = build_failure_audit(predictions, [answered, trap], rescore=False)
    assert "## ANSWERED -> ANSWERED" not in saved
    rescored = build_failure_audit(predictions, [answered, trap], rescore=True)
    assert "## ANSWERED -> ANSWERED (N=1)" in rescored
    assert "section_consistency" in rescored
    assert "## INSUFFICIENT_EVIDENCE -> ANSWERED (N=1)" in rescored
    assert "(general)" in rescored
    assert "Something unexplained" in rescored

    pred_path, task_path = tmp_path / "p.jsonl", tmp_path / "t.jsonl"
    pred_path.write_text(
        "".join(json.dumps(p) + "\n" for p in predictions), encoding="utf-8"
    )
    task_path.write_text(
        "".join(
            json.dumps(t.model_dump(mode="json")) + "\n" for t in (answered, trap)
        ),
        encoding="utf-8",
    )
    out_path = tmp_path / "audit.md"
    code = inspect_main(
        ["--predictions", str(pred_path), "--tasks", str(task_path),
         "--rescore", "--out", str(out_path)]
    )
    assert code == 0
    assert "section_consistency" in out_path.read_text(encoding="utf-8")
