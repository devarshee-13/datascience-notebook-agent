"""DABStep benchmark evaluator.

Paper : "DABStep: Data Analysis Benchmark for Step-Wise Evaluation"
        (Cabannes et al., 2025) — https://arxiv.org/abs/2506.23719
HF    : https://huggingface.co/datasets/adyen/DABStep
Blog  : https://huggingface.co/blog/dabstep

HuggingFace schema (actual)
---------------------------
  Splits  : "default" (450 problems, answers withheld — leaderboard)
             "dev"    (10 problems, answers provided — for local eval)
  Columns : task_id, question, answer, guidelines, level

  NOTE: Data files (financial CSVs/Parquets) are NOT in the HF dataset.
        They must be downloaded separately from the DABStep GitHub:
        https://github.com/adyen-examples/DABStep

  The dev split covers Adyen payment-processing data for a single merchant
  (Belles_cookbook_store).  Questions reference:
    - transactions.csv  — individual payment records
    - fees.json / fees.csv — fee schedule per card scheme / ACI / account type
    - (possibly other files)

Evaluation
----------
  Answer extraction: the agent's stdout is compared to the ground-truth answer
  using numeric match (≤ 1% relative tolerance) or exact string match.
  The `guidelines` field specifies the expected answer format per problem.

Agent adaptation
----------------
  - Seed a session cell that loads all relevant data files.
  - Send the question as a single query.
  - Parse the last line of stdout as the answer.
  - Compare to ground truth.

Known gaps (see docs/evaluation.md):
  - Data files must be downloaded separately.
  - Without data files the agent cannot compute answers — all scores = 0.
  - Hard problems require cross-referencing multiple tables (fee schedule
    + transaction data + merchant metadata).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from eval.harness import AgentEvaluator, Problem, ProblemResult
from eval.metrics import numeric_match, string_match

logger = logging.getLogger(__name__)

# Files expected in data_dir for the dev split
_DEV_DATA_FILES = [
    "transactions.csv",
    "fees.json",
]


def _load_dabstep(split: str = "dev") -> list[dict]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        raise RuntimeError("Install with: uv add datasets")
    # Actual splits: "default" (no answers) and "dev" (10 problems with answers)
    hf_split = "dev" if split in ("dev", "test") else "default"
    ds = load_dataset("adyen/DABStep", split=hf_split)
    return [dict(row) for row in ds]


def _build_seed_cell(data_dir: Optional[Path], level: str) -> Optional[dict]:
    """Build a data-loading cell if data_dir is provided."""
    if data_dir is None:
        return None
    lines = ["import pandas as pd", "import numpy as np", "import json"]
    txn = data_dir / "transactions.csv"
    if txn.exists():
        lines.append(f"transactions = pd.read_csv(r'{txn}')")
    fees_json = data_dir / "fees.json"
    fees_csv = data_dir / "fees.csv"
    if fees_json.exists():
        lines.append(f"with open(r'{fees_json}') as _f: fees = json.load(_f)")
    elif fees_csv.exists():
        lines.append(f"fees = pd.read_csv(r'{fees_csv}')")
    # Load any remaining CSVs
    for p in sorted(data_dir.glob("*.csv")):
        if p.name != "transactions.csv" and p.name != "fees.csv":
            vname = p.stem.replace("-", "_").replace(" ", "_")
            lines.append(f"{vname} = pd.read_csv(r'{p}')")
    return {"source": "\n".join(lines), "stdout": "", "success": True}


class DABStepEvaluator(AgentEvaluator):
    """Evaluates the agent on DABStep.

    Args:
        split:       "dev"     — 10 problems, answers available, for local eval.
                     "default" — 450 problems, answers withheld (leaderboard only).
        difficulty:  Filter to "easy", "hard", or None = all.
        data_dir:    Path to local directory with the DABStep data files
                     (transactions.csv, fees.json, …).
                     If None, seed cells are skipped and scores will be 0.
        numeric_tol: Relative tolerance for numeric answer comparison.
    """

    benchmark_name = "dabstep"

    def __init__(
        self,
        split: str = "dev",
        difficulty: Optional[str] = None,
        data_dir: Optional[str | Path] = None,
        numeric_tol: float = 0.01,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.split = split
        self.difficulty = difficulty
        self.data_dir = Path(data_dir) if data_dir else None
        self.numeric_tol = numeric_tol

        if split == "default":
            logger.warning(
                "DABStep 'default' split has no ground-truth answers. "
                "Use split='dev' for local scoring."
            )

    def load_problems(self) -> list[Problem]:
        raw = _load_dabstep(self.split)

        if self.difficulty:
            raw = [t for t in raw if t.get("level") == self.difficulty]

        if self.data_dir is None:
            logger.warning(
                "No data_dir provided for DABStep. "
                "Seed cells will be empty — agent cannot load data, scores will be 0. "
                "Download data from https://github.com/adyen-examples/DABStep"
            )

        problems = []
        for task in raw:
            seed = _build_seed_cell(self.data_dir, task.get("level", ""))
            guidelines = task.get("guidelines", "")
            query = (
                f"{task['question']}\n\n"
                f"Format requirement: {guidelines}\n"
                f"Print only the final answer on the last line of output."
            )
            problems.append(Problem(
                id=f"dabstep_{task['task_id']}",
                query=query,
                seed_cells=[seed] if seed else [],
                metadata={
                    "answer": task.get("answer", ""),
                    "level": task.get("level", ""),
                    "guidelines": guidelines,
                    "has_data": self.data_dir is not None,
                },
            ))

        logger.info(
            "Loaded %d DABStep problems (split=%s, difficulty=%s, data_dir=%s)",
            len(problems), self.split, self.difficulty or "all",
            str(self.data_dir) if self.data_dir else "NONE",
        )
        return problems

    def score(self, problem: Problem, result: ProblemResult) -> float:
        expected = problem.metadata.get("answer", "")
        if not expected:
            # No ground-truth (default split) — cannot score
            result.metadata["score_reason"] = "no_ground_truth"
            return 0.0
        if result.agent_error or not result.stdout:
            result.metadata["score_reason"] = "no_output"
            return 0.0

        # Use the last non-empty line as the answer
        lines = [l.strip() for l in result.stdout.strip().splitlines() if l.strip()]
        predicted = lines[-1] if lines else ""

        if numeric_match(predicted, expected, rel_tol=self.numeric_tol):
            result.metadata["score_reason"] = "numeric_match"
            return 1.0
        if string_match(predicted, expected):
            result.metadata["score_reason"] = "string_match"
            return 1.0

        result.metadata["score_reason"] = "mismatch"
        result.metadata["predicted"] = predicted
        result.metadata["expected"] = expected
        return 0.0

    def _extra_metrics(self, results: list[ProblemResult]) -> dict:
        metrics: dict = {}
        for level in ("easy", "hard"):
            subset = [r for r in results if r.metadata.get("level") == level]
            if subset:
                metrics[f"pass_rate_{level}"] = (
                    sum(1 for r in subset if r.score >= 1.0) / len(subset)
                )
        return metrics
