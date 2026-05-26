#!/usr/bin/env python
"""CLI runner for benchmark evaluation.

Usage examples
--------------
# DS-1000, all libraries, pass@1
python eval/run_eval.py --benchmark ds1000

# DS-1000, Pandas + NumPy only, first 50 problems
python eval/run_eval.py --benchmark ds1000 --libraries Pandas,Numpy --max 50

# DSBench data_analysis track
python eval/run_eval.py --benchmark dsbench --data-dir /path/to/DSBench

# DABStep, easy difficulty, single-query mode
python eval/run_eval.py --benchmark dabstep --difficulty easy --mode single

# Check API is reachable before running
python eval/run_eval.py --check
"""
from __future__ import annotations

import argparse
import logging
import sys

import httpx
from rich.console import Console
from rich.table import Table

console = Console()
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def _check_api(api_url: str) -> bool:
    try:
        r = httpx.get(f"{api_url}/health", timeout=5)
        r.raise_for_status()
        console.print(f"[green]✓ Agent API reachable at {api_url}[/green]")
        return True
    except Exception as exc:
        console.print(f"[red]✗ Cannot reach agent API at {api_url}: {exc}[/red]")
        console.print("  Start the server with:  bash scripts/start.sh")
        return False


def _print_result(br) -> None:
    console.rule(f"[bold]{br.benchmark}[/bold]")
    console.print(br.summary())

    if br.extra_metrics:
        table = Table("Metric", "Value", title="Per-category breakdown")
        for k, v in sorted(br.extra_metrics.items()):
            table.add_row(k, f"{v:.3f}" if isinstance(v, float) else str(v))
        console.print(table)

    # Top failures
    failures = [r for r in br.results if r.status != "pass"][:5]
    if failures:
        console.rule("[yellow]Sample failures[/yellow]")
        for r in failures:
            console.print(f"  [dim]{r.problem_id}[/dim]  agent_error={r.agent_error or '—'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the DS Notebook Agent on benchmarks")
    parser.add_argument("--benchmark",
                        choices=["ds1000", "dsbench", "dsbench_local", "dabstep"],
                        help="Which benchmark to run")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000",
                        help="Agent API base URL")
    parser.add_argument("--max", type=int, default=None, dest="max_problems",
                        help="Limit number of problems (for quick smoke tests)")
    parser.add_argument("--no-execute", action="store_true",
                        help="Dry-run: generate code but don't execute it (scores will be 0)")
    parser.add_argument("--results-dir", default="eval/results",
                        help="Directory to write JSON result files")
    parser.add_argument("--check", action="store_true",
                        help="Check API health and exit")

    # DS-1000 options
    parser.add_argument("--libraries", default=None,
                        help="DS-1000: comma-separated library list, e.g. Pandas,Numpy")

    # DSBench options
    parser.add_argument("--data-dir", default=None,
                        help="DSBench/DABStep: path to local dataset directory")
    parser.add_argument("--track", default="data_analysis",
                        choices=["data_analysis", "data_modeling"],
                        help="DSBench: which track to evaluate")

    # DABStep options
    parser.add_argument("--mode", default="single", choices=["single", "multi"],
                        help="DABStep: single-query or multi-step mode")
    parser.add_argument("--difficulty", default=None,
                        choices=["easy", "medium", "hard"],
                        help="DABStep: filter by difficulty")
    parser.add_argument("--split", default="dev",
                        choices=["dev", "default"],
                        help="DABStep: HuggingFace split (dev has ground-truth answers)")

    args = parser.parse_args()

    if not _check_api(args.api_url):
        sys.exit(1)
    if args.check:
        return

    if not args.benchmark:
        parser.error("--benchmark is required (unless using --check)")

    common = dict(
        api_url=args.api_url,
        execute=not args.no_execute,
        max_problems=args.max_problems,
        results_dir=args.results_dir,
    )

    if args.benchmark == "ds1000":
        from eval.benchmarks.ds1000 import DS1000Evaluator
        libs = args.libraries.split(",") if args.libraries else None
        evaluator = DS1000Evaluator(libraries=libs, **common)

    elif args.benchmark == "dsbench":
        if not args.data_dir:
            console.print("[red]--data-dir is required for dsbench (use dsbench_local for smoke tests)[/red]")
            sys.exit(1)
        from eval.benchmarks.dsbench import DSBenchEvaluator
        evaluator = DSBenchEvaluator(data_dir=args.data_dir, track=args.track, **common)

    elif args.benchmark == "dsbench_local":
        from eval.benchmarks.dsbench import DSBenchLocalEvaluator
        evaluator = DSBenchLocalEvaluator(data_root=args.data_dir or "data", **common)

    elif args.benchmark == "dabstep":
        from eval.benchmarks.dabstep import DABStepEvaluator
        evaluator = DABStepEvaluator(
            split=getattr(args, "split", "dev"),
            difficulty=args.difficulty,
            data_dir=args.data_dir,
            **common,
        )

    with console.status(f"[bold cyan]Running {args.benchmark}…[/bold cyan]"):
        br = evaluator.run()

    _print_result(br)


if __name__ == "__main__":
    main()
