"""Pydantic schemas for structured LLM outputs."""
from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class PlanStep(BaseModel):
    step: int
    description: str = Field(description="One-sentence description of what this step does")
    imports_needed: List[str] = Field(default_factory=list)


class AgentPlan(BaseModel):
    """Structured plan produced by the Plan node."""

    reasoning: str = Field(description="Brief analysis of the user query and notebook state")
    steps: List[PlanStep] = Field(description="Ordered list of implementation steps")
    variables_needed: List[str] = Field(
        default_factory=list,
        description="Existing notebook variables this cell will consume",
    )
    variables_produced: List[str] = Field(
        default_factory=list,
        description="New variables or side-effects this cell will produce",
    )


class GeneratedCell(BaseModel):
    """A single executable notebook cell produced by the Generate node."""

    reasoning: str = Field(description="Concise explanation of implementation choices")
    imports: List[str] = Field(
        default_factory=list,
        description="Any new import statements required (can be empty if already imported)",
    )
    code: str = Field(
        description="Complete, self-contained Python code for this notebook cell. "
        "Must be valid Python 3.10+ with no ellipsis or placeholders."
    )


class DebugAction(str, Enum):
    fix_logic = "fix_logic"
    fix_imports = "fix_imports"
    fix_types = "fix_types"
    fix_api = "fix_api"        # wrong library API / deprecated method
    give_up = "give_up"


class DebugPatch(BaseModel):
    """Structured debug response — categorises the error and rewrites the cell."""

    error_category: DebugAction
    root_cause: str = Field(description="One-sentence diagnosis of the error")
    code: str = Field(description="Corrected Python code for the notebook cell")


class DataFrameSchema(BaseModel):
    """Snapshot of a pandas DataFrame's schema inferred from notebook context."""

    name: str
    columns: List[str]
    dtypes: dict[str, str]   # column → dtype string
    shape: Optional[tuple[int, int]] = None
    sample_head: Optional[str] = None   # str(df.head(3))


class NotebookCell(BaseModel):
    """A single executed notebook cell stored in session context."""

    cell_id: int
    source: str
    stdout: str = ""
    stderr: str = ""
    success: bool = True


class ExecutionResult(BaseModel):
    stdout: str = ""
    stderr: str = ""
    success: bool
    timed_out: bool = False
    memory_exceeded: bool = False
