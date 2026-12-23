"""Benchmark runner + comparator tests (mocked client, fully offline)."""

import json
import urllib.request
from pathlib import Path

import pytest

from eval.compare_runs import compare_runs
from eval.compare_runs import main as compare_main
from eval.run_benchmark import (
    UrllibBenchmarkClient,
    run_benchmark,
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
