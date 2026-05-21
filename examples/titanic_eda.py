"""
Sample use case: Titanic EDA via the terminal UI's underlying API.

Run:  uv run python examples/titanic_eda.py

This script:
1. Creates an agent session.
2. Seeds the session with two "already-executed" context cells
   (import + CSV load) so the agent knows what variables exist.
3. Issues three natural-language queries that demonstrate the
   Plan→Generate→Execute→Debug loop.
4. Prints the generated code and stdout for each query.
"""
from __future__ import annotations

import sys
import textwrap

import httpx
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

API_URL = "http://127.0.0.1:8000"
console = Console()


def post(client: httpx.Client, path: str, **kwargs) -> dict:
    r = client.post(f"{API_URL}{path}", **kwargs)
    r.raise_for_status()
    return r.json()


def main():
    with httpx.Client(timeout=300) as client:
        # ── 1. Create session ─────────────────────────────────────────────────
        console.rule("[bold cyan]Creating session[/bold cyan]")
        sess = post(client, "/sessions", json={})
        sid = sess["session_id"]
        console.print(f"Session ID: [dim]{sid}[/dim]")

        # ── 2. Seed context cells ─────────────────────────────────────────────
        # Cell 0 — imports (already executed by the user)
        post(client, f"/sessions/{sid}/cells", json={
            "source": "import pandas as pd\nimport numpy as np",
            "stdout": "",
            "stderr": "",
            "success": True,
        })

        # Cell 1 — load Titanic dataset from seaborn (no file needed)
        post(client, f"/sessions/{sid}/cells", json={
            "source": textwrap.dedent("""\
                import seaborn as sns
                df = sns.load_dataset('titanic')
                print(df.shape)
                print(df.dtypes)
            """),
            "stdout": "(891, 15)\n"
                      "survived         int64\npclass           int64\nsex         object\n"
                      "age            float64\nsibsp            int64\n...",
            "stderr": "",
            "success": True,
        })

        console.print("[green]✓ Context cells seeded[/green]")

        # ── 3. Queries ────────────────────────────────────────────────────────
        queries = [
            "Show the survival rate by passenger class as a horizontal bar chart.",
            "Plot the age distribution of survivors vs non-survivors using overlapping histograms.",
            "Train a logistic regression model to predict survival using pclass, sex, and age. "
            "Print the accuracy on the test set.",
        ]

        for i, query in enumerate(queries, 1):
            console.rule(f"[bold magenta]Query {i}/{len(queries)}[/bold magenta]")
            console.print(f"[italic]{query}[/italic]\n")

            with console.status("[cyan]Agent running…[/cyan]", spinner="dots"):
                resp = post(client, f"/sessions/{sid}/query", json={"query": query})

            status = resp.get("status")
            debug_n = resp.get("debug_attempts", 0)

            if status == "done":
                console.print(f"[green]✓ Done[/green]"
                              + (f"  (debug attempts used: {debug_n})" if debug_n else ""))
                code = resp.get("final_code", "")
                if code:
                    console.print(Panel(
                        Syntax(code, "python", theme="monokai", line_numbers=True),
                        title="[cyan]Generated Cell[/cyan]",
                        border_style="cyan",
                    ))
                stdout = resp.get("stdout", "")
                if stdout:
                    console.print(Panel(stdout.strip(), title="stdout", border_style="green"))
            else:
                console.print(f"[red]✗ Failed[/red]  (debug attempts: {debug_n})")
                err = resp.get("agent_error") or resp.get("stderr") or "unknown error"
                console.print(Panel(err, title="[red]Error[/red]", border_style="red"))
                sys.exit(1)

        console.rule("[bold green]All queries completed successfully[/bold green]")


if __name__ == "__main__":
    main()
