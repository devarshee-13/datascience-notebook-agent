# DS Notebook Agent

LangGraph agentic pipeline for data science notebook assistance.  
Fine-tunes **Qwen/Qwen3-4B** via QLoRA and wraps it in a  
**Plan → Generate → Execute → Debug** loop with structured Pydantic outputs.

---

## Repo layout

```
ds-notebook-agent/
├── pyproject.toml               # uv-managed deps
├── .env.example                 # copy → .env
├── scripts/
│   ├── start.sh                 # ONE-COMMAND startup (vllm + API + UI)
│   ├── serve_model.sh           # vllm OpenAI-compat server for Qwen3-4B
│   └── build_sandbox.sh         # build Apptainer .sif (cluster only)
├── src/
│   ├── agent/
│   │   ├── state.py             # LangGraph AgentState
│   │   ├── schemas.py           # Pydantic I/O schemas
│   │   ├── prompts.py           # system prompts + few-shot examples
│   │   ├── sandbox.py           # subprocess / Apptainer code executor
│   │   ├── nodes.py             # plan / generate / execute / debug nodes
│   │   └── graph.py             # compiled LangGraph graph
│   ├── api/
│   │   ├── main.py              # FastAPI server
│   │   └── models.py            # API request/response models
│   └── ui/
│       └── terminal.py          # Rich terminal UI
├── fine_tuning/
│   ├── prepare_data.py          # filter + format jupyter-agent-dataset
│   ├── train.py                 # QLoRA SFTTrainer
│   └── config.yaml              # all hyperparameters
├── sandbox/
│   └── Apptainer.def            # frozen Python 3.10 container
├── examples/
│   └── titanic_eda.py           # sample E2E use case (Titanic EDA)
└── tests/
    └── test_agent.py            # unit + integration tests
```

---

## Quick start

### 1. Install deps

```bash
# requires Python 3.10 and uv
pip install uv
cd ds-notebook-agent
uv sync
```

### 2. Configure

```bash
cp .env.example .env
# edit .env — set VLLM_MODEL, ports, etc.
```

### 3. Start everything

```bash
bash scripts/start.sh
```

This launches (in order):
1. **vllm** serving `Qwen/Qwen3-4B` on port 8001
2. **FastAPI** agent API on port 8000
3. **Terminal UI** — type queries interactively

### 4. Run the Titanic sample

```bash
# while start.sh is running in another terminal
uv run python examples/titanic_eda.py
```

---

## Agent workflow

```
User query
    │
    ▼
extract_schemas   ← auto-detect DataFrames from prior cells
    │
    ▼
plan              ← structured AgentPlan (JSON / Pydantic)
    │
    ▼
generate          ← GeneratedCell with imports + code
    │
    ▼
execute           ← subprocess sandbox (30s timeout, 2GB cap)
    │
  success? ──yes──► append cell to session → done
    │
    no (≤3 retries)
    │
    ▼
debug             ← DebugPatch: diagnose stderr → rewrite cell
    │
    └──────────────► execute (retry)
```

---

## FastAPI endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET  | `/health` | Liveness check |
| POST | `/sessions` | Create a new notebook session |
| GET  | `/sessions/{id}` | Get session state |
| DELETE | `/sessions/{id}` | Delete session |
| POST | `/sessions/{id}/cells` | Push an already-executed cell into context |
| POST | `/sessions/{id}/query` | Run the full agent loop for one query |

---

## Fine-tuning

```bash
# 1. Prepare dataset (filters benchmark overlap, formats chat template)
uv run --extra train python fine_tuning/prepare_data.py

# 2. Train (requires GPU node with bitsandbytes + CUDA)
uv run --extra train python fine_tuning/train.py
```

Trained adapter is saved to `checkpoints/qwen3-4b-ds-agent/final/`.  
Point `LORA_ADAPTER_PATH` in `.env` to that directory — `serve_model.sh`  
will load it automatically.

---

## Cluster (Tillicum) deployment

```bash
# Build the Apptainer image once
bash scripts/build_sandbox.sh

# In .env:
USE_APPTAINER=true
APPTAINER_SIF=sandbox/ds_agent.sif

bash scripts/start.sh
```

---

## Tests

```bash
uv run pytest -v
```
