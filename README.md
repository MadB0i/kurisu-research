# kurisu-research

Local evidence-grounded research, citation verification, and
zero-hallucination synthesis engine (Phase 1 foundation for
`Kurisu-4B-Research`). Phase 1 is pure Python / CPU: no GPU, no ML
dependencies, no LLM-as-a-judge.

## Research Output Contract

Every model response must contain exactly five sections, in order:

| Section | Rule |
|---|---|
| `## Verdict` | One of `ANSWERED`, `PARTIALLY_ANSWERED`, `CONFLICTING_SOURCES`, `INSUFFICIENT_EVIDENCE` |
| `## Synthesis` | Every factual sentence carries an inline citation, e.g. `[S1]` or `[S1][S2]` |
| `## Evidence` | `- [S1] "exact verbatim substring from source S1"` per bullet |
| `## Contradictions` | `None.` or `- [S1] vs [S2]: ...` bullets |
| `## Missing Evidence` | `None.` or bullets naming what the sources do not cover |

`kurisu_research/prompts.py` holds the canonical system prompt and the
user-prompt formatter (numbered `[S1]`, `[S2]`, ... sources) that enforce
this contract. `kurisu_research/schema.py` defines `ResearchTask`,
`SourceDoc`, `ResearchOutput`, `ClaimEvidence`, `ContradictionItem`, and
`VerificationReport` (Pydantic).

## Deterministic verifier

`eval/parser.py` strictly parses raw model text (it never raises on
malformed output; problems become structured parse errors).
`eval/verifier.py` scores a completion against a task with six
sub-scores in `[0.0, 1.0]`:

- `format_compliance` — all 5 sections present, in order, valid verdict
- `citation_validity` — every `[S#]` exists in the task sources (any invented ID → 0)
- `quote_grounding` — every Evidence quote is a normalized verbatim substring of the exact cited source (whitespace/smart-quotes normalized only)
- `verdict_accuracy` — output verdict equals the expected verdict
- `contradiction_recall` — on conflicting cases, both conflicting IDs appear in `## Contradictions`
- `claim_citation_coverage` — every Synthesis sentence carries a valid citation

Weighted overall (`0.15/0.20/0.20/0.20/0.10/0.15`) is the reward;
`passed` is a strict gate requiring every sub-score to be `1.0`.

```python
from eval.verifier import compute_reward

report = compute_reward(raw_model_output, task)  # task: ResearchTask or dict
report.reward      # float in [0, 1] — GRPO/RLVR reward
report.passed      # bool — zero-hallucination gate
report.scores      # per-criterion sub-scores
report.failures    # structured reasons, e.g. "invalid_citation:S99"
```

The same function is the benchmark evaluator and (later) the verifiable
reward for GRPO training — one scorer, no judge model.

## Layout

```
configs/model_config.yaml        # Qwen/Qwen3.5-4B default, Qwen/Qwen3-4B fallback
kurisu_research/schema.py        # Pydantic contract schemas
kurisu_research/prompts.py       # system prompt + user prompt formatter
eval/parser.py                   # strict section/citation/quote parser
eval/verifier.py                 # deterministic scorer + compute_reward
eval/seed_cases.jsonl            # 12 seed cases, 2 per core mode
tests/                           # parser + verifier pytest suites
```

Seed modes: single-source synthesis, multi-source synthesis, direct
contradiction, unanswerable trap, partial evidence, near-miss
distractor (2 cases each).

## Phase 2: dataset pipeline

`data/corpora.py` ingests local JSONL (always offline) and, lazily via
the optional `hf` extra (`pip install -e ".[hf]"`), SciFact / QASPER /
PubMedQA / HotpotQA / SQuAD v2 into normalized `ResearchTask`s with
deterministic `[S1]...` IDs and SHA-256 document hashes.
`data/trap_builder.py` derives unanswerable traps, partial-evidence
compound questions, contradiction cases, and shuffled/padded variants
with remapped gold IDs.

```bash
# Verifier-gated teacher distillation (OpenAI-compatible endpoint, stdlib HTTP)
python -m data.distill_sft --input tasks.jsonl --output sft.jsonl \
  --rejected-output rejected.jsonl --model <teacher> \
  --base-url http://localhost:11434/v1 --api-key-env OPENAI_API_KEY \
  --repair-attempts 1 --resume

# Zero-leakage Union-Find splitting (shared doc/query => same split)
python -m data.build_splits --sft-input sft.jsonl --tasks-input tasks.jsonl \
  --out-dir data/splits --seed 42

# Quality gates; exits non-zero on any failure
python -m data.audit_dataset --data-dir data/splits --max-tokens 4096 \
  --report-out data/audit_report.json
```

Splitting emits `train_sft.jsonl`, `val_sft.jsonl`, `train_grpo.jsonl`,
and `benchmark_test.jsonl`. The auditor re-verifies all SFT outputs,
checks cross-split leakage, verdict and citation-position
distributions, and token lengths (tiktoken if installed, else
`chars // 4`, labeled in the report), writing JSON + Markdown reports.

## Phase 3: corpus prep, benchmark, training

```bash
# Balanced raw task pool (offline JSONL; --hf-datasets with the hf extra)
python -m data.prepare_corpus --local-jsonl tasks.jsonl \
  --output data/raw_tasks.jsonl --target-count 1000 --seed 42

# Benchmark any OpenAI-compatible endpoint; verify + compare runs
python -m eval.run_benchmark --input data/splits/benchmark_test.jsonl \
  --model <model> --base-url http://localhost:11434/v1 \
  --out-dir runs/base --resume --strip-think
python -m eval.compare_runs --runs base=runs/base/summary.json \
  sft=runs/sft/summary.json --out comparison.md

# Kaggle/Colab 2-stage training (install the train extra on the GPU box)
pip install -e ".[train]"
python -m training.train_sft --config configs/train_sft.yaml \
  --train-file data/splits/train_sft.jsonl \
  --val-file data/splits/val_sft.jsonl --output-dir outputs/sft --dry-run
python -m training.train_grpo --config configs/train_grpo.yaml \
  --train-file data/splits/train_grpo.jsonl \
  --sft-adapter outputs/sft/adapter --output-dir outputs/grpo --dry-run
python -m training.export_gguf --adapter-dir outputs/grpo/adapter \
  --output-dir outputs/gguf --quants Q4_K_M Q5_K_M Q8_0 --dry-run
ollama create kurisu-4b-research -f packaging/Modelfile
```

GPU libraries (`torch`, `unsloth`, `trl`, `transformers`, `peft`) are
optional (`.[train]`) and lazy-imported only inside full training/export
runs; config checks and `--dry-run` work on CPU with no network.

## Phase 4: gold suite, local CLI, demo, HF cards

```bash
# 40-case adversarial gold suite (10 per verdict, 8 per domain)
python -m eval.run_benchmark --input eval/gold_cases.jsonl \
  --model kurisu-4b-research --out-dir runs/gold

# Local CLI with live citation/quote verification (needs a local server)
ollama pull kurisu-4b-research  # or: ollama create kurisu-4b-research -f packaging/Modelfile
kurisu-research --query "What do the sources say?" --sources notes.txt paper.md
kurisu-research --query "Q?" --source-text "Inline evidence." --json

# Gradio HF Space demo (optional extra; CPU tests need no gradio)
pip install -e ".[app]"
python app/gradio_app.py

# Render HF cards from real audit/benchmark JSON artifacts
python -m packaging.render_cards --dataset-audit data/audit_report.json \
  --benchmark-runs base=runs/base/summary.json sft=runs/sft/summary.json \
  --out-dir packaging
```

End-to-end: prepare corpus → distill (verifier-gated) → zero-leakage
splits → audit → SFT → GRPO → GGUF/Ollama → benchmark on
`eval/gold_cases.jsonl` → compare runs → render cards. The Kaggle
notebook at `notebooks/kurisu_4b_kaggle.ipynb` automates the training
half of this flow. `gradio`/`huggingface_hub` stay optional/lazy.

## Run

Requires Python 3.10+. Runtime deps: `pydantic`, `PyYAML`.

```bash
pip install -e ".[dev]"
pytest
ruff check .
python -c "from eval.verifier import load_tasks; print(len(load_tasks('eval/seed_cases.jsonl')))"
```

## License

Apache-2.0 (see `LICENSE`).
