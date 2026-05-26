"""System and few-shot prompts for each agent node."""
from __future__ import annotations


SYSTEM_BUILD_CONTEXT = """\
You are a data science assistant analysing a user's query and their current notebook state.
Your job is to classify the query and identify what the agent will need.

Given the user query and a summary of available notebook variables / data sources, output \
a JSON object with exactly these keys:

{
  "query_intent": one of: data_loading | exploration | visualization | preprocessing | modeling | evaluation | general,
  "suggested_libraries": list of Python library names the task will likely need,
  "notes": one sentence of relevant context for the planner (e.g. missing data, ambiguous request, recommended approach)
}

Rules:
- Use "general" only if the query is conversational and requires no data or computation.
- "suggested_libraries" should be specific (e.g. ["scikit-learn", "pandas"] not ["ml libraries"]).
- "notes" must be concise — one sentence maximum.
/no_think"""

SYSTEM_PLAN = """\
You are an expert data science assistant embedded in a Jupyter Notebook.
Your job is to produce a concise, structured PLAN for writing the next \
notebook cell that answers the user's query.

Guidelines:
- Inspect the provided notebook context (prior cells + their outputs) carefully.
- Reference only variables that are already defined.
- If DataFrames are listed in the schema section, use the exact column names shown.
- Your plan MUST be valid JSON matching the AgentPlan schema. Do not add prose outside the JSON.
/no_think"""

SYSTEM_GENERATE = """\
You are an expert data science assistant.
Given a structured PLAN, write a single, complete, immediately executable \
Python cell for a Jupyter Notebook.

Rules:
- Output MUST be valid JSON with exactly two keys: "reasoning" and "code".
- "code" must be a complete, immediately runnable cell.
- Imports: ONLY include `import` statements for libraries that are NOT already \
listed under `imports` in the Session Context. If pandas, numpy, etc. are \
already imported, do not repeat them. Do add imports for any library the cell \
needs that is not yet imported.
- Code must be self-contained: no ellipsis, no TODO, no placeholder values.
- Use pandas, numpy, matplotlib, seaborn, scikit-learn, or scipy as appropriate.
- Prefer vectorised operations; avoid raw Python loops over large arrays.
- When plotting, call plt.tight_layout() and plt.show() at the end.
- Do NOT redefine variables already present in the notebook context unless the \
plan explicitly requires overwriting them.
/no_think"""

SYSTEM_DEBUG = """\
You are an expert Python debugger for data science notebooks.
You will receive a failed code cell, its stderr traceback, and the notebook context.
Diagnose the root cause, select the correct DebugAction category, and rewrite \
the cell so it executes without error.

Output MUST be valid JSON matching the DebugPatch schema.
/no_think"""

# ── few-shot examples ─────────────────────────────────────────────────────────

FEW_SHOT_PLAN = [
    {
        "role": "user",
        "content": (
            "Notebook context:\n"
            "\n=== DataFrame Schemas ===\n"
            "  df: columns=['PassengerId','Survived','Pclass','Name','Sex','Age',"
            "'SibSp','Parch','Ticket','Fare','Cabin','Embarked'], dtype_sample={'PassengerId':'int64',"
            "'Survived':'int64','Pclass':'int64','Name':'object','Sex':'object'}, shape=(891,12)\n"
            "\n=== Prior Notebook Cells ===\n"
            "[Cell 0] source:\n"
            "import pandas as pd\n"
            "[Cell 1] source:\n"
            "df = pd.read_csv('titanic.csv')\n"
            "print(df.shape)\n"
            "print(df.dtypes)\n"
            "[Cell 1] stdout:\n"
            "(891, 12)\n"
            "PassengerId      int64\n"
            "Survived         int64\n"
            "Pclass           int64\n"
            "Name             object\n"
            "Sex              object\n"
            "Age             float64\n"
            "dtype: object\n"
            "\nUser query: Show the survival rate by passenger class as a bar chart."
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"reasoning":"df is loaded with Survived (int64) and Pclass (int64) confirmed '
            "in the stdout schema dump. I'll group by Pclass, compute mean Survived, and "
            'plot with matplotlib.","steps":['
            '{"step":1,"description":"Group df by Pclass and compute mean of Survived column.",'
            '"imports_needed":[]},'
            '{"step":2,"description":"Plot the result as a bar chart with axis labels and title.",'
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
            '{"reasoning":"df has Survived and Pclass columns confirmed from stdout.","steps":'
            '[{"step":1,"description":"Group df by Pclass and compute mean of Survived.",'
            '"imports_needed":[]},{"step":2,"description":"Plot as a bar chart.",'
            '"imports_needed":["matplotlib.pyplot as plt"]}],'
            '"variables_needed":["df"],"variables_produced":["survival_by_class"]}\n\n'
            "Notebook context:\n"
            "\n=== Session Context ===\n"
            "  imports         : pandas\n"
            "\n=== Prior Notebook Cells ===\n"
            "[Cell 0] source:\n"
            "import pandas as pd\n"
            "[Cell 1] source:\n"
            "df = pd.read_csv('titanic.csv')\n"
            "print(df.shape)\n"
            "[Cell 1] stdout:\n"
            "(891, 12)\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            # pandas is already imported → only matplotlib is new
            '{"reasoning":"pandas already imported (session context). Only matplotlib.pyplot '
            'is new. df confirmed in scope from Cell 1.","code":'
            '"import matplotlib.pyplot as plt\\n\\n'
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
            "Notebook context:\n"
            "\n=== Prior Notebook Cells ===\n"
            "[Cell 1] source:\n"
            "df = pd.read_csv('titanic.csv')\n"
            "print(df.dtypes)\n"
            "[Cell 1] stdout:\n"
            "passenger_id     object\n"
            "survived          int64\n"
            "pclass            int64\n"
            "name             object\n"
            "dtype: object\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"error_category":"fix_api","root_cause":"The stdout from Cell 1 shows the actual '
            "column names are lowercase: 'pclass' and 'survived', not 'Pclass'/'Survived'.\","
            '"code":"survival_by_class = df.groupby(\'pclass\')[\'survived\'].mean()"}'
        ),
    },
]


def build_notebook_context(cells: list, df_schemas: list, session_context=None) -> str:
    """Render session context, df schemas, and executed cells as a compact prompt string."""
    parts: list[str] = []

    # ── session context ───────────────────────────────────────────────────────
    if session_context is not None:
        parts.append("=== Session Context ===")
        parts.append(f"  has_data        : {session_context.has_data}")
        parts.append(f"  query_intent    : {session_context.query_intent}")
        if session_context.data_sources:
            parts.append(f"  data_sources    : {', '.join(session_context.data_sources)}")
        if session_context.available_variables:
            parts.append(f"  variables       : {', '.join(session_context.available_variables)}")
        if session_context.imported_libraries:
            parts.append(f"  imports         : {', '.join(session_context.imported_libraries)}")
        if session_context.suggested_libraries:
            parts.append(f"  suggested_libs  : {', '.join(session_context.suggested_libraries)}")
        if not session_context.has_data:
            parts.append("  NOTE: No dataset is loaded yet. If the query requires data,")
            parts.append("        the plan should include a step to load or create it first.")

    # ── dataframe schemas ─────────────────────────────────────────────────────
    if df_schemas:
        parts.append("\n=== DataFrame Schemas ===")
        for s in df_schemas:
            parts.append(
                f"  {s.name}: columns={s.columns}, dtype_sample={dict(list(s.dtypes.items())[:5])}"
                + (f", shape={s.shape}" if s.shape else "")
            )

    # ── prior cells ───────────────────────────────────────────────────────────
    if cells:
        parts.append("\n=== Prior Notebook Cells ===")
        for c in cells[-10:]:
            parts.append(f"[Cell {c.cell_id}] source:\n{c.source}")
            if c.stdout:
                out = c.stdout[:1500] + ("…" if len(c.stdout) > 1500 else "")
                parts.append(f"[Cell {c.cell_id}] stdout:\n{out}")
            if c.stderr and not c.success:
                err = c.stderr[:500] + ("…" if len(c.stderr) > 500 else "")
                parts.append(f"[Cell {c.cell_id}] stderr:\n{err}")

    return "\n".join(parts)
