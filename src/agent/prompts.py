"""System and few-shot prompts for each agent node."""
from __future__ import annotations


SYSTEM_PLAN = """\
You are an expert data science assistant embedded in a Jupyter Notebook.
Your job is to produce a concise, structured PLAN for writing the next \
notebook cell that answers the user's query.

Guidelines:
- Inspect the provided notebook context (prior cells + their outputs) carefully.
- Reference only variables that are already defined.
- If DataFrames are listed in the schema section, use the exact column names shown.
- Your plan MUST be valid JSON matching the AgentPlan schema. Do not add prose outside the JSON.
"""

SYSTEM_GENERATE = """\
You are an expert data science assistant.
Given a structured PLAN, write a single, complete, immediately executable \
Python cell for a Jupyter Notebook.

Rules:
- Output MUST be valid JSON matching the GeneratedCell schema.
- Code must be self-contained: no ellipsis, no TODO, no placeholder values.
- Use pandas, numpy, matplotlib, seaborn, scikit-learn, or scipy as appropriate.
- Prefer vectorised operations; avoid raw Python loops over large arrays.
- When plotting, call plt.tight_layout() and plt.show() at the end.
- Do NOT redefine variables already present in the notebook context unless the \
plan explicitly requires overwriting them.
"""

SYSTEM_DEBUG = """\
You are an expert Python debugger for data science notebooks.
You will receive a failed code cell, its stderr traceback, and the notebook context.
Diagnose the root cause, select the correct DebugAction category, and rewrite \
the cell so it executes without error.

Output MUST be valid JSON matching the DebugPatch schema.
"""

# ── few-shot examples ─────────────────────────────────────────────────────────

FEW_SHOT_PLAN = [
    {
        "role": "user",
        "content": (
            "Notebook context:\n"
            "Cell 0 source: import pandas as pd\n"
            "Cell 1 source: df = pd.read_csv('titanic.csv')\n"
            "Cell 1 stdout: (891, 12)\n\n"
            "DataFrame schemas:\n"
            "  df — columns: ['PassengerId','Survived','Pclass','Name','Sex','Age',"
            "'SibSp','Parch','Ticket','Fare','Cabin','Embarked'], shape: (891,12)\n\n"
            "User query: Show the survival rate by passenger class as a bar chart."
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"reasoning":"The df variable is available with Survived and Pclass columns. '
            "I'll group by Pclass, compute mean Survived, and plot with matplotlib.\","
            '"steps":['
            '{"step":1,"description":"Group df by Pclass and compute mean of Survived.",'
            '"imports_needed":[]},'
            '{"step":2,"description":"Plot the result as a bar chart with labels and title.",'
            '"imports_needed":["matplotlib.pyplot as plt"]}'
            "],"
            '"variables_needed":["df"],'
            '"variables_produced":["survival_by_class"]}'
        ),
    },
]

FEW_SHOT_GENERATE = [
    {
        "role": "user",
        "content": (
            "Plan:\n"
            '{"reasoning":"…","steps":[{"step":1,"description":"Group df by Pclass and '
            'compute mean of Survived.","imports_needed":[]},{"step":2,"description":'
            '"Plot the result as a bar chart.","imports_needed":["matplotlib.pyplot as plt"]}],'
            '"variables_needed":["df"],"variables_produced":["survival_by_class"]}\n\n'
            "Notebook context:\n"
            "Cell 0 source: import pandas as pd\n"
            "Cell 1 source: df = pd.read_csv('titanic.csv')\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"reasoning":"Straightforward groupby + bar plot. matplotlib already imported '
            'in prior cells? No — adding the import here to be safe.","imports":["import '
            'matplotlib.pyplot as plt"],"code":"import matplotlib.pyplot as plt\\n\\n'
            "survival_by_class = df.groupby('Pclass')['Survived'].mean()\\n\\n"
            "fig, ax = plt.subplots()\\n"
            "survival_by_class.plot(kind='bar', ax=ax, color='steelblue', edgecolor='white')\\n"
            "ax.set_xlabel('Passenger Class')\\n"
            "ax.set_ylabel('Survival Rate')\\n"
            "ax.set_title('Survival Rate by Passenger Class')\\n"
            "ax.set_xticklabels(ax.get_xticklabels(), rotation=0)\\n"
            'plt.tight_layout()\\nplt.show()"}'
        ),
    },
]

FEW_SHOT_DEBUG = [
    {
        "role": "user",
        "content": (
            "Failed code:\n"
            "survival_by_class = df.groupby('Pclass')['Survived'].mean()\n\n"
            "Stderr:\n"
            "KeyError: 'Pclass'\n\n"
            "DataFrame schema:\n"
            "  df — columns: ['passenger_id','survived','pclass','name'], shape: (891,4)\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"error_category":"fix_api","root_cause":"Column is named \'pclass\' '
            "(lowercase) in this dataset, not 'Pclass'.\","
            '"code":"survival_by_class = df.groupby(\'pclass\')[\'survived\'].mean()"}'
        ),
    },
]


def build_notebook_context(cells: list, df_schemas: list) -> str:
    """Render executed notebook cells + df schemas as a compact context string."""
    parts: list[str] = []

    if df_schemas:
        parts.append("=== DataFrame Schemas ===")
        for s in df_schemas:
            parts.append(
                f"  {s.name}: columns={s.columns}, dtype_sample={dict(list(s.dtypes.items())[:5])}"
                + (f", shape={s.shape}" if s.shape else "")
            )

    if cells:
        parts.append("\n=== Prior Notebook Cells ===")
        for c in cells[-10:]:   # last 10 cells to stay within context budget
            parts.append(f"[Cell {c.cell_id}] source:\n{c.source}")
            if c.stdout:
                out = c.stdout[:500] + ("…" if len(c.stdout) > 500 else "")
                parts.append(f"[Cell {c.cell_id}] stdout:\n{out}")
            if c.stderr and not c.success:
                err = c.stderr[:300] + ("…" if len(c.stderr) > 300 else "")
                parts.append(f"[Cell {c.cell_id}] stderr:\n{err}")

    return "\n".join(parts)
