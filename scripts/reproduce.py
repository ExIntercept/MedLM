"""One-command reproduction harness for MedShield-GW."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CPU_COMMANDS = [
    [sys.executable, "-m", "pytest", "-q", "-p", "tests.ci_stubs", "--ignore=tests/live"],
    [sys.executable, "scripts/triage_guardrail_eval.py"],
    [sys.executable, "scripts/dose_grounding_eval.py"],
    [sys.executable, "scripts/judge_audit.py"],
    [sys.executable, "scripts/consolidate_phase3.py"],
    [sys.executable, "scripts/paper_figures.py"],
]


def run_cmd(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}")
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce MedShield-GW tests, CPU benchmarks, and paper figures.")
    parser.add_argument("--mode", choices=["cpu", "gpu-info"], default="cpu",
                        help="'cpu' runs all tests, deterministic safety evals, consolidation, and figures.")
    args = parser.parse_args()

    if args.mode == "cpu":
        for cmd in CPU_COMMANDS:
            run_cmd(cmd)
        print("\nCPU reproduction complete. Outputs updated in docs/paper/.")
    else:
        print(
            "Full LLM/VLM benchmarks require an 8-16 GB GPU with Ollama.\n"
            "Run colab/kaggle_paper_eval_runner.ipynb on Kaggle (GPU T4/P100) to regenerate all LLM checkpoints,\n"
            "then extract results into the repo and run: python scripts/reproduce.py --mode cpu"
        )


if __name__ == "__main__":
    main()
