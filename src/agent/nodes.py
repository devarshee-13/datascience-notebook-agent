"""LangGraph node functions: plan, generate, execute, debug, extract_schemas."""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.agent import prompts as P
from src.agent.sandbox import execute_code
from src.agent.schemas import (
    AgentPlan,
    DataFrameSchema,
    DebugPatch,
    ExecutionResult,
    GeneratedCell,
    NotebookCell,
)
from src.agent.state import AgentState

logger = logging.getLogger(__name__)


# ── LLM factory ──────────────────────────────────────────────────────────────

def _make_llm(temperature: float = 0.0) -> ChatOpenAI:
    import os
    return ChatOpenAI(
        base_url=os.getenv("VLLM_BASE_URL", "http://localhost:8001/v1"),
        model=os.getenv("VLLM_MODEL", "Qwen/Qwen3-4B"),
        api_key="not-needed",
        temperature=temperature,
    )


def _extract_json(text: str) -> dict[str, Any]:
    """Strip markdown fences and parse the first JSON object in *text*."""
    # remove ```json … ``` fences
    text = re.sub(r"```(?:json)?\s*", "", text).replace("```", "")
    # find first { … } block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in LLM output: {text[:200]}")
    return json.loads(match.group())


def _notebook_context(state: AgentState) -> str:
    return P.build_notebook_context(
        state.get("notebook_cells", []),
        state.get("dataframe_schemas", []),
    )


# ── Node: extract_schemas ─────────────────────────────────────────────────────

async def extract_schemas_node(state: AgentState) -> dict:
    """
    Parse the most recent notebook cells for DataFrame definitions and
    populate dataframe_schemas.  This runs a quick heuristic scan — no LLM call.
    """
    schemas: list[DataFrameSchema] = list(state.get("dataframe_schemas", []))
    existing_names = {s.name for s in schemas}

    for cell in state.get("notebook_cells", []):
        if not cell.success:
            continue
        # look for patterns like: df = pd.read_csv(…) or df = pd.DataFrame(…)
        for m in re.finditer(r"(\w+)\s*=\s*pd\.(read_\w+|DataFrame)\(", cell.source):
            varname = m.group(1)
            if varname in existing_names:
                continue
            # Try to extract schema from stdout if printed (e.g. df.dtypes or df.info())
            schemas.append(DataFrameSchema(name=varname, columns=[], dtypes={}))
            existing_names.add(varname)

    return {"dataframe_schemas": schemas, "status": "planning"}


# ── Node: plan ────────────────────────────────────────────────────────────────

async def plan_node(state: AgentState) -> dict:
    llm = _make_llm(temperature=0.0)
    ctx = _notebook_context(state)

    messages = [
        SystemMessage(content=P.SYSTEM_PLAN),
        *[HumanMessage(content=m["content"]) if m["role"] == "user"
          else SystemMessage(content=m["content"])
          for m in P.FEW_SHOT_PLAN],
        HumanMessage(content=f"Notebook context:\n{ctx}\n\nUser query: {state['user_query']}"),
    ]

    response = await llm.ainvoke(messages)
    raw = response.content

    try:
        data = _extract_json(raw)
        plan = AgentPlan(**data)
    except Exception as exc:
        logger.warning("Plan parse failed: %s — raw: %s", exc, raw[:300])
        plan = AgentPlan(
            reasoning="(parse error — proceeding with minimal plan)",
            steps=[],
        )

    return {
        "plan": plan,
        "status": "generating",
        "messages": [HumanMessage(content=state["user_query"])],
    }


# ── Node: generate ────────────────────────────────────────────────────────────

async def generate_node(state: AgentState) -> dict:
    llm = _make_llm(temperature=0.2)
    ctx = _notebook_context(state)
    plan_json = state["plan"].model_dump_json() if state.get("plan") else "{}"

    messages = [
        SystemMessage(content=P.SYSTEM_GENERATE),
        *[HumanMessage(content=m["content"]) if m["role"] == "user"
          else SystemMessage(content=m["content"])
          for m in P.FEW_SHOT_GENERATE],
        HumanMessage(content=f"Plan:\n{plan_json}\n\nNotebook context:\n{ctx}"),
    ]

    response = await llm.ainvoke(messages)
    raw = response.content

    try:
        data = _extract_json(raw)
        cell = GeneratedCell(**data)
    except Exception as exc:
        logger.warning("Generate parse failed: %s", exc)
        # Fall back: treat the entire raw output as code
        cell = GeneratedCell(reasoning="(parse error)", code=raw)

    return {"generated_cell": cell, "status": "executing"}


# ── Node: execute ─────────────────────────────────────────────────────────────

async def execute_node(state: AgentState) -> dict:
    cell = state.get("generated_cell")
    if not cell:
        return {
            "execution_result": ExecutionResult(
                stderr="No cell to execute", success=False
            ),
            "status": "debugging",
        }

    code = "\n".join(cell.imports) + ("\n\n" if cell.imports else "") + cell.code
    result = await execute_code(code)

    updates: dict = {"execution_result": result}

    if result.success:
        # Append to notebook history
        cells: list[NotebookCell] = list(state.get("notebook_cells", []))
        new_id = (cells[-1].cell_id + 1) if cells else 0
        cells.append(
            NotebookCell(
                cell_id=new_id,
                source=code,
                stdout=result.stdout,
                stderr=result.stderr,
                success=True,
            )
        )
        updates["notebook_cells"] = cells
        updates["final_code"] = code
        updates["status"] = "done"
    else:
        updates["status"] = "debugging"

    return updates


# ── Node: debug ───────────────────────────────────────────────────────────────

async def debug_node(state: AgentState) -> dict:
    llm = _make_llm(temperature=0.0)
    cell = state.get("generated_cell")
    result = state.get("execution_result")
    ctx = _notebook_context(state)

    failed_code = cell.code if cell else "<no code>"
    stderr = result.stderr if result else "<no stderr>"

    messages = [
        SystemMessage(content=P.SYSTEM_DEBUG),
        *[HumanMessage(content=m["content"]) if m["role"] == "user"
          else SystemMessage(content=m["content"])
          for m in P.FEW_SHOT_DEBUG],
        HumanMessage(
            content=(
                f"Failed code:\n{failed_code}\n\n"
                f"Stderr:\n{stderr}\n\n"
                f"Notebook context:\n{ctx}"
            )
        ),
    ]

    response = await llm.ainvoke(messages)
    raw = response.content

    try:
        data = _extract_json(raw)
        patch = DebugPatch(**data)
    except Exception as exc:
        logger.warning("Debug parse failed: %s", exc)
        patch = DebugPatch(
            error_category="fix_logic",
            root_cause="parse error",
            code=failed_code,
        )

    # Overwrite generated_cell.code with the patched version
    patched_cell = GeneratedCell(
        reasoning=f"[debug attempt {state.get('debug_attempts', 0) + 1}] {patch.root_cause}",
        imports=cell.imports if cell else [],
        code=patch.code,
    )

    return {
        "debug_patch": patch,
        "generated_cell": patched_cell,
        "debug_attempts": state.get("debug_attempts", 0) + 1,
        "status": "executing",
    }
