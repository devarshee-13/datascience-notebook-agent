# Agent Evaluation Design

This document describes the evaluation strategy for the DS Notebook Agent:
which benchmarks to run, how well the current agent fits each one, and what
work is still needed before results will be meaningful.

---

## Benchmarks

### DS-1000

| Property | Detail |
|---|---|
| Paper | Lai et al., ICML 2023 — [arxiv 2211.11501](https://arxiv.org/abs/2211.11501) |
| Size | 1 000 problems across 7 libraries |
| Libraries | NumPy (133), Pandas (291), Matplotlib (155), SciPy (106), Scikit-learn (172), TensorFlow (45), PyTorch (68) |
| Source | Stack Overflow questions, de-contaminated |
| Format | Code completion: a context snippet + `[FILL IN]` marker; agent must produce the missing lines |
| Evaluation | Execute generated code + test assertions; pass@1 or pass@k |
| Dataset | `pip install ds1000` or `datasets` → `xlangai/DS-1000` |

**Fit for our agent:** Good but requires adaptation. DS-1000 is single-turn and completion-based; our agent is multi-turn and generation-based. We adapt by seeding the problem context as a prior cell, then querying "complete the code above". This is imperfect — the agent may re-state context code instead of just filling the gap.

**Estimated difficulty:** Moderate. The agent's plan→generate loop handles library-specific operations well. Hardest problems require precise API knowledge (e.g., exact scikit-learn parameter names).

---

### DSBench

| Property | Detail |
|---|---|
| Paper | Jing et al., ICLR 2025 — [arxiv 2409.07703](https://arxiv.org/abs/2409.07703) |
| Size | 466 data-analysis tasks + 74 data-modeling tasks |
| Source | Kaggle competitions + ModelOff challenges |
| Format | Natural-language question over one or more data files; answer is a specific value |
| Evaluation | Analysis: exact/numeric match. Modeling: Relative Performance Gap (RPG) vs. human |
| Dataset | [github.com/LiqiangJing/DSBench](https://github.com/LiqiangJing/DSBench) |
| SOTA | Best agent: 34.12% task completion on analysis track (as of 2024) |

**Fit for our agent:** Well-aligned for the data-analysis track. Our multi-turn loop
(load data → explore → query) matches the intended workflow. The data-modeling track
requires producing a predictions file, which the agent does not currently support.

**Estimated difficulty:** Hard. Tasks involve multimodal context (text + multiple tables),
long contexts, and complex reasoning chains.

---

### DABStep

| Property | Detail |
|---|---|
| Paper | Cabannes et al., 2025 — [arxiv 2506.23719](https://arxiv.org/abs/2506.23719) |
| Size | 450+ multi-step challenges |
| Source | Adyen financial analytics |
| Format | Complex analytical question over financial data; factoid answer |
| Evaluation | Automatic correctness; per-step scoring available |
| Dataset | `datasets` → `adyen/DABStep`; public leaderboard |
| SOTA | ~14-16% on the hardest setup (as of mid-2025) |

**Fit for our agent:** Excellent conceptual fit — DABStep is explicitly designed for
multi-step agents. The challenge is domain complexity: financial data schemas,
cross-referencing documentation, heterogeneous file formats (Parquet, Excel).

**Estimated difficulty:** Very hard. Even frontier models achieve only ~16%. Good as
a stretch goal or for gap analysis.

---

## What is missing from this benchmark list

The three benchmarks above test code generation correctness, end-to-end task completion,
and multi-step reasoning. The gaps below round out a comprehensive picture:

| Missing benchmark | Why it matters |
|---|---|
| **MLAgentBench** (Huang et al., 2024) | ML engineering tasks: iterative model training, hyperparameter search, Kaggle competition loops. Tests the agent's ability to improve a model over multiple turns. |
| **InfiAgent-DABench** (Hu et al., 2024) | 57 data-analysis tasks with code execution and output verification; lighter than DSBench, good for fast iteration during development. |
| **SciCode** (Tian et al., 2024) | Scientific coding (physics, chemistry, biology); tests whether the agent generalises beyond standard DS libraries. |
| **BigCodeBench** (Zhuo et al., 2024) | 1140 function-level tasks including DS; broader than DS-1000 and actively maintained. Useful for tracking general code-gen quality. |
| **MLE-bench** (Chan et al., 2024) | OpenAI's ML engineering benchmark; 75 Kaggle competitions end-to-end. Closest real-world proxy for what a DS agent should do. |

**Recommended prioritisation:**
1. DS-1000 — low effort to run, standardised metric, good for code-gen ablations
2. InfiAgent-DABench — fast feedback, well-documented
3. DSBench analysis track — best proxy for real Kaggle-style workflows
4. DABStep — hardest, most informative for multi-step reasoning quality
5. MLAgentBench / MLE-bench — require more infrastructure but most realistic

---

## Current agent readiness

### What works today

| Capability | Status |
|---|---|
| Generate Python code from natural language | ✅ |
| Execute code in isolated sandbox | ✅ |
| Self-debug on traceback (up to 3 retries) | ✅ |
| Multi-turn sessions (variables persist across queries) | ✅ |
| Prior cell outputs visible in LLM context | ✅ |
| Skip re-importing already-imported libraries | ✅ |
| Pandas, NumPy, Matplotlib, scikit-learn, SciPy in sandbox | ✅ |

### Gaps that block evaluation

#### 1. Answer extraction from stdout

DS-1000, DSBench, and DABStep all require comparing the agent's answer to a ground
truth value. Currently `score()` in each evaluator does a naive `numeric_match` on
raw stdout. This will fail if:
- The agent prints explanatory text before the answer (e.g. "The result is 42.3")
- The answer is embedded in a DataFrame repr
- The answer is a list or dictionary

**Fix needed:** An LLM-based or regex-based answer extraction step that pulls a
structured answer out of free-form stdout.

#### 2. No temperature control per query

Evaluation should use `temperature=0` for reproducibility. Currently temperature
is set inside `generate_node` (`0.2`) and `debug_node` (`0.0`) and cannot be
overridden via the API.

**Fix needed:** Add `temperature: float | None = None` to `QueryRequest`; pass it
through to `_make_llm()` in `nodes.py`.

#### 3. No pass@k support

DS-1000 is standardly reported as pass@1, but pass@k is more informative. This
requires calling the agent k times per problem and computing the unbiased estimator.
The harness code supports this (`n_samples` parameter) but the agent itself has
no way to force diversity across samples at k > 1.

**Fix needed:** Confirm that temperature > 0 in generate_node produces meaningfully
different outputs; add `seed` parameter to inhibit caching effects.

#### 4. No Parquet / Excel read support in seed cells

DABStep and DSBench include `.parquet` and `.xlsx` files. The sandbox has pandas
installed (which supports both), but the seed cell builder in the evaluators
generates `pd.read_csv()` calls by default.

**Fix needed:** The evaluator code in `dsbench.py` and `dabstep.py` already handles
this by checking file extensions; ensure `openpyxl` (already a dep) and `pyarrow`
are installed in the sandbox environment.

#### 5. No file output primitive

DSBench modeling track and MLE-bench require the agent to produce a predictions
file. The agent currently has no mechanism to write files and expose them to the
caller.

**Fix needed (future):** Add a `workspace_dir` concept where the sandbox can
write files, and the API returns a link or the file content.

#### 6. Agent treats all tasks as multi-turn

DS-1000 is single-turn. Our harness works around this by seeding the context cell,
but the agent still goes through build_context → plan → generate, adding latency
and occasionally producing plan steps that are misaligned with a completion task.

**Fix needed (minor):** A `mode: "completion"` option that skips `plan_node` and
sends directly to `generate_node` with the context cell as the prompt prefix.

#### 7. No cross-document reasoning

DABStep's hardest problems require reading documentation files (PDFs, Excel specs)
alongside tabular data. The agent has no document ingestion capability.

**Fix needed (significant):** A document-reading node that chunks and embeds
reference documentation and provides relevant excerpts to the context.

---

## Recommended immediate changes

In priority order, these changes unblock meaningful evaluation results:

| Priority | Change | File | Effort |
|---|---|---|---|
| 1 | Add `temperature` to `QueryRequest` and propagate to `_make_llm()` | `api/models.py`, `nodes.py` | Small |
| 2 | Answer-extraction utility (regex + LLM fallback) | `eval/metrics.py` | Medium |
| 3 | Install `pyarrow` as a dependency | `pyproject.toml` | Trivial |
| 4 | Add `n_samples` loop to harness for pass@k | `eval/harness.py` | Small |
| 5 | Completion mode that skips plan_node | `agent/graph.py`, `api/models.py` | Medium |

---

## Running evaluations

### Prerequisites

```bash
# Agent server must be running
bash scripts/start.sh &    # or in a separate terminal

# Install eval dependencies
pip install datasets ds1000   # DS-1000 and DABStep via HuggingFace
git clone https://github.com/LiqiangJing/DSBench   # DSBench (local files needed)
```

### Quick smoke test (5 problems, DS-1000 Pandas only)

```bash
python eval/run_eval.py \
  --benchmark ds1000 \
  --libraries Pandas \
  --max 5
```

### Full DS-1000

```bash
python eval/run_eval.py --benchmark ds1000
```

### DSBench analysis track

```bash
python eval/run_eval.py \
  --benchmark dsbench \
  --data-dir /path/to/DSBench \
  --track data_analysis
```

### DABStep easy tier

```bash
python eval/run_eval.py \
  --benchmark dabstep \
  --difficulty easy \
  --mode single
```

Results are written to `eval/results/<benchmark>_<timestamp>.json`.

---

## Expected performance (rough estimates)

These are rough order-of-magnitude estimates for the current agent (Qwen3-4B base,
no fine-tuning). They should be treated as sanity-check targets, not goals.

| Benchmark | Metric | Expected range | Notes |
|---|---|---|---|
| DS-1000 | pass@1 | 25–40% | Competitive small-model range; Qwen3-4B is strong on code |
| DSBench analysis | task completion | 15–25% | Well below human (≈70%); multi-step reasoning is the bottleneck |
| DABStep overall | accuracy | 5–12% | Very hard; domain-specific financial knowledge required |

After QLoRA fine-tuning on notebook-specific data, DS-1000 pass@1 should improve
5-15 percentage points. DSBench and DABStep gains depend more on reasoning capability
than code-generation syntax.
