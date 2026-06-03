# DS Notebook Agent — Repository Folder Structure

This document describes the layout of the `ds-notebook-agent` repository and what each part is for.

> **Note:** Generated or local-only paths (`.venv/`, `__pycache__/`, `.git/`) are omitted.

---

## Tree

```
ds-notebook-agent/
│
├── README.md                 # Main docs: setup, usage, architecture
├── pyproject.toml            # Python project + dependencies (uv/pip)
├── uv.lock                   # Locked dependency versions
├── .python-version           # Python version hint (3.10+)
├── .env.example              # Config template (copy → .env)
├── .env                      # Your local config (ports, model names)
├── dsstar.pdf                # DS-STAR paper/reference (local copy)
│
├── scripts/                  # Shell scripts to run the stack
│   ├── start.sh              # Model + API + terminal UI (one command)
│   ├── serve_model.sh        # MLX (Mac) or vLLM (Linux GPU) only
│   └── build_sandbox.sh      # Build Apptainer image for cluster
│
├── src/                      # Application source code
│   ├── agent/                # LangGraph agent (core workflow)
│   │   ├── graph.py          # Pipeline wiring (nodes + branches)
│   │   ├── nodes.py          # build_context, plan, generate, execute, debug
│   │   ├── state.py          # AgentState (shared dict between nodes)
│   │   ├── schemas.py        # Pydantic JSON shapes (Plan, Cell, Debug, …)
│   │   ├── prompts.py        # System prompts + few-shots + context builder
│   │   ├── sandbox.py        # Safe Python execution
│   │   └── magic.py          # Jupyter %agent extension
│   │
│   ├── api/                  # HTTP server
│   │   ├── main.py           # FastAPI: sessions, /query, /health
│   │   └── models.py         # Request/response types
│   │
│   └── ui/                   # User interfaces
│       └── terminal.py       # Text REPL (Query: prompt)
│
├── notebooks/                # Demo notebooks
│   ├── churn_analysis.ipynb  # Main demo (%agent + churn data)
│   └── agent_interactive.ipynb  # Lower-level ask()/seed() API demo
│
├── data/                     # Sample datasets
│   ├── churn.csv             # Customer churn demo (300 rows)
│   └── aita_results.csv      # Reddit AITA sample data
│
├── docs/                     # Extra documentation
│   ├── evaluation.md         # Benchmarks, eval strategy, gaps
│   └── folder-structure.md   # This file
│
├── eval/                     # Benchmark / stress-testing harness
│   ├── run_eval.py           # CLI: run DS-1000, DSBench, DABStep, …
│   ├── harness.py            # Base evaluator (HTTP → agent API)
│   ├── metrics.py            # Scoring helpers (numeric match, etc.)
│   ├── benchmarks/           # Per-benchmark loaders + scorers
│   │   ├── ds1000.py
│   │   ├── dsbench.py
│   │   └── dabstep.py
│   └── results/              # JSON outputs from past eval runs
│
├── fine_tuning/              # Optional QLoRA training
│   ├── prepare_data.py       # Build training JSONL from HF dataset
│   ├── train.py              # Train adapter on Qwen3-4B
│   └── config.yaml           # Hyperparameters
│
├── sandbox/                  # Cluster execution environment
│   └── Apptainer.def         # Container recipe (Tillicum / Apptainer)
│
├── tests/                    # Automated tests (pytest, mocked LLM)
│   ├── test_agent.py
│   ├── test_sandbox_state.py
│   ├── test_cell_output_context.py
│   └── test_import_dedup.py
│
└── logs/                     # Runtime logs (created when you start)
    ├── api.log               # FastAPI / agent
    └── vllm.log              # MLX model server (name is historical)
```

---

## Paths not shown above

| Path | Purpose |
|------|---------|
| `.venv/` | Virtual environment created by `uv sync` |
| `.git/` | Git version control |
| `notebooks/.ipynb_checkpoints/` | Jupyter auto-save checkpoints |

---

## Quick reference: where to look

| Goal | Start here |
|------|------------|
| Run the app | `scripts/start.sh`, `README.md` |
| Understand the agent workflow | `src/agent/graph.py`, `nodes.py`, `prompts.py` |
| Jupyter integration | `src/agent/magic.py`, `notebooks/churn_analysis.ipynb` |
| HTTP API | `src/api/main.py`, `src/api/models.py` |
| Run benchmarks | `eval/run_eval.py`, `docs/evaluation.md` |
| Fine-tune the model | `fine_tuning/` |
| Configuration | `.env.example` → `.env` |

---

## Agent pipeline (related files)

```
User query
    → src/api/main.py          (POST /sessions/{id}/query)
    → src/agent/graph.py       (LangGraph)
    → src/agent/nodes.py       (build_context → plan → generate → execute ↔ debug)
    → src/agent/sandbox.py     (when execute=true)
    → localhost:8001           (MLX / vLLM model server)
```

---

*See README.md for authoritative setup instructions.*
