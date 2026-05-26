"""DS-1000 benchmark evaluator.

Paper : "DS-1000: A Natural and Reliable Benchmark for Data Science Code Generation"
        (Lai et al., ICML 2023) — https://arxiv.org/abs/2211.11501
Data  : huggingface datasets "xlangai/DS-1000"  (split="test", 1000 samples)
Repo  : https://github.com/xlang-ai/DS-1000

HuggingFace schema (actual)
---------------------------
  prompt          : problem description
  reference_code  : correct solution
  code_context    : test harness — defines generate_test_case(), exec_test(),
                    and exec_context (a template string with [insert] placeholder)
  metadata        : {library, problem_id, …}

Evaluation
----------
  1. Extract exec_context from code_context.
  2. Replace [insert] with the generated solution.
  3. Execute via test_execution() defined in code_context.
  4. If no AssertionError → pass@1.

Agent adaptation
----------------
  - Seed a session cell with the exec_context prefix (everything before [insert]).
  - Query: "Write the missing Python code that sets result = <answer>."
  - Run returned code through the official test harness.

Known gaps (see docs/evaluation.md):
  - Agent may re-state context code instead of just filling the gap.
  - Temperature not configurable per-query yet.
"""
from __future__ import annotations

import logging
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from eval.harness import AgentEvaluator, Problem, ProblemResult
from eval.metrics import pass_at_k_bulk

logger = logging.getLogger(__name__)

LIBRARIES = ["Numpy", "Pandas", "Matplotlib", "Scipy", "Sklearn", "Tensorflow", "Pytorch"]


def _load_ds1000(libraries: list[str]) -> list[dict]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        raise RuntimeError("Install with: uv add datasets")

    ds = load_dataset("xlangai/DS-1000", split="test")
    rows = []
    for row in ds:
        lib = row["metadata"]["library"]
        if lib not in libraries:
            continue
        rows.append({
            "id": f"{lib}_{row['metadata']['problem_id']}",
            "lib": lib,
            "prompt": row["prompt"],
            "reference_code": row["reference_code"],
            "code_context": row["code_context"],
        })
    return rows


def _extract_exec_context(code_context: str) -> str:
    """Pull the exec_context template string out of code_context."""
    m = re.search(r'exec_context\s*=\s*r?"""(.*?)"""', code_context, re.DOTALL)
    if m:
        return m.group(1)
    # fallback: return empty so scoring gracefully fails
    return ""


def _run_test(solution: str, code_context: str, timeout: int = 30) -> tuple[bool, str]:
    """Execute the official DS-1000 test harness with solution inserted."""
    exec_ctx = _extract_exec_context(code_context)
    if not exec_ctx:
        return False, "Could not extract exec_context from code_context"

    script = code_context + f"\n\ntry:\n    test_execution({solution!r})\nexcept Exception as _e:\n    raise _e\n"
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(script)
        path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True, text=True, timeout=timeout,
        )
        return proc.returncode == 0, proc.stderr.strip()
    except subprocess.TimeoutExpired:
        return False, f"TimeoutError: exceeded {timeout}s"
    finally:
        Path(path).unlink(missing_ok=True)


def _build_context_prefix(code_context: str) -> str:
    """Return the exec_context template up to (not including) [insert]."""
    exec_ctx = _extract_exec_context(code_context)
    if "[insert]" in exec_ctx:
        return exec_ctx.split("[insert]")[0].strip()
    return exec_ctx.strip()


class DS1000Evaluator(AgentEvaluator):
    """Evaluates the agent on DS-1000.

    Args:
        libraries:   Subset of DS-1000 libraries to evaluate.  None = all 7.
        k:           k for pass@k reporting.
        n_samples:   Times to call the agent per problem (for pass@k > 1).
    """

    benchmark_name = "ds1000"

    def __init__(
        self,
        libraries: Optional[list[str]] = None,
        k: int = 1,
        n_samples: int = 1,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.libraries = [l.capitalize() for l in (libraries or LIBRARIES)]
        self.k = k
        self.n_samples = n_samples

    def load_problems(self) -> list[Problem]:
        raw = _load_ds1000(self.libraries)
        problems = []
        for r in raw:
            prefix = _build_context_prefix(r["code_context"])

            # Do NOT seed the prefix as an executable session cell.
            # DS-1000 prefixes can be partial function headers (e.g. `def f(df):`)
            # that are syntactically incomplete — executing them in the sandbox
            # causes IndentationError.  Instead, embed the prefix as text in the
            # query so the LLM can read it without the sandbox ever running it.
            # Scoring still works because _run_test() re-runs the full
            # code_context (prefix + generated code + assertions) in a subprocess.
            if prefix:
                query = (
                    f"Complete the following Python code.\n"
                    f"The setup code below defines the variables and context.\n"
                    f"Write ONLY the missing implementation that fills the `[insert]` gap "
                    f"and assigns the answer to `result`.  Do NOT restate the setup code.\n\n"
                    f"=== Setup (do not repeat) ===\n```python\n{prefix}\n```\n\n"
                    f"=== Problem ===\n{r['prompt']}"
                )
            else:
                query = (
                    f"Complete the Python code. "
                    f"Write only the missing implementation that assigns the answer to `result`.\n\n"
                    f"Problem:\n{r['prompt']}"
                )

            problems.append(Problem(
                id=r["id"],
                query=query,
                seed_cells=[],   # no executable seed cell — prefix is text-only context
                metadata={
                    "lib": r["lib"],
                    "code_context": r["code_context"],
                    "reference_code": r["reference_code"],
                },
            ))
        logger.info("Loaded %d DS-1000 problems (%s)", len(problems), ", ".join(self.libraries))
        return problems

    def score(self, problem: Problem, result: ProblemResult) -> float:
        if not result.generated_code:
            return 0.0
        code_context = problem.metadata.get("code_context", "")
        passed, stderr = _run_test(result.generated_code, code_context)
        result.metadata["test_stderr"] = stderr[:300] if stderr else ""
        return 1.0 if passed else 0.0

    def _extra_metrics(self, results: list[ProblemResult]) -> dict:
        by_lib: dict[str, list[float]] = {}
        for r in results:
            lib = r.metadata.get("lib", "unknown")
            by_lib.setdefault(lib, []).append(r.score)
        return {
            f"pass_rate_{lib}": sum(s >= 1.0 for s in scores) / len(scores)
            for lib, scores in by_lib.items()
        }
