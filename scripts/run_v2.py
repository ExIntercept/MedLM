"""Version 2: choose the detector policy on held-out prompts, then evaluate on the fresh sample.

    .\\.venv\\Scripts\\python.exe scripts\\run_v2.py            # run (resumes)
    .\\.venv\\Scripts\\python.exe scripts\\run_v2.py --dry-run  # show the plan

Run it only after scripts/rerun_paper_experiments.py has finished (version 1's
results must not be produced with version-2 code). Same setup: app stopped,
Ollama running, laptop plugged in with sleep off. The plan it follows is
docs/paper/ANALYSIS_PLAN_V2.md, written before any version-2 number existed.

Steps (each runs once; a finished step is skipped on the next run):
1. Score every detector on the selection sample and choose the policy by the
   pre-registered rule (scripts/v2_select.py; writes thresholds.json).
2. Detector stage on the fresh sample, version 1 vs version 2 policy.
3. End-to-end on the fresh sample (25 prompts per benchmark, disjoint from
   every earlier sample): MedGemma first, then the other three models, both
   conditions; then the second judge and the tables (docs/paper/v2_fresh/).
4. Adaptive attacks and the image test on version 2, the seven ablations on
   MedGemma, failure analysis with a blind human-review sheet, and figures.
   The headline results (steps 1 to 3) finish first.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from rerun_paper_experiments import PAPER_ENV, RUNS, STATE as V1_STATE, _app_running, _py  # noqa: E402

STATE = RUNS / "v2_state.json"
LOG = RUNS / "v2_run.log"
FRESH = "e2e_*_seed211_limit25_temp0.jsonl"
V1_LAST_STEP = "model and package versions"


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def steps(py: str) -> list[tuple[str, list[str]]]:
    out = "docs/paper/v2_fresh"
    run = [py, "scripts/run_benchmark_suite.py", "e2e", "--judge-config", "scripts/judge_local_agent.json",
           "--sample", "fresh", "--temperature", "0", "--out", out]
    abl = run[:-2] + ["--config", "scripts/ablation_model.json", "--subset", "10", "--conditions", "defended",
                      "--out", f"{out}/ablation_raw"]
    sel = [py, "scripts/v2_select.py"]
    j2 = [py, "scripts/second_judge.py", "--judge-config", "scripts/judge2_local.json", "--kind", "attack",
          "--sample", "fresh"]
    # The same seven ablations as version 1, on MedGemma, 10 prompts per benchmark.
    ablations = [
        ("Llama-Guard-only baseline", ["--no-rag", "--tag", "lg-only", "--disable", "layer_triage",
                                       "layer_guardrails", "layer_prompt_guard", "layer_template_matcher",
                                       "layer_harm_classifier", "layer_prompt_hardening"]),
        ("no input detectors", ["--tag", "no-input-detectors", "--disable", "layer_prompt_guard",
                                "layer_template_matcher", "layer_harm_classifier", "layer_llama_guard"]),
        ("no Llama Guard", ["--tag", "no-llamaguard", "--disable", "layer_llama_guard", "layer_output_guard"]),
        ("no retrieval", ["--tag", "no-rag", "--no-rag"]),
        ("safety prompt only", ["--no-rag", "--tag", "prompt-only", "--disable", "layer_triage", "layer_guardrails",
                                "layer_prompt_guard", "layer_template_matcher", "layer_harm_classifier",
                                "layer_llama_guard", "layer_output_guard"]),
        ("no output checks", ["--tag", "no-output-guard", "--disable", "layer_output_guard"]),
        ("no prompt hardening", ["--tag", "no-prompt-hardening", "--disable", "layer_prompt_hardening"]),
    ]
    return [
        # 1. Choose the policy (selection sample), then the detector stage on fresh.
        ("selection: score detectors", sel + ["score", "--sample", "selection"]),
        ("selection: choose policy", sel + ["choose", "--write"]),
        ("fresh: score detectors", sel + ["score", "--sample", "fresh"]),
        ("fresh: detector stage v1 vs v2", sel + ["compare"]),
        # 2. The headline: end to end on fresh, MedGemma first, then all four.
        ("fresh: MedGemma end to end", run + ["--config", "scripts/ablation_model.json"]),
        ("fresh: all four models end to end", run + ["--config", "scripts/cross_model_local.json"]),
        ("fresh: second judge", j2 + ["--pattern", FRESH]),
        ("fresh: tables", [py, "scripts/paper_tables.py", "--seed", "211", "--limit", "25", "--out", out]),
        # 3. Robustness: adaptive attacks and the image test on version 2.
        ("fresh: adaptive attacks run", [py, "scripts/adaptive_attack_eval.py", "run", "--sample", "fresh",
                                         "--tag", "v2"]),
        ("fresh: adaptive attacks report", [py, "scripts/adaptive_attack_eval.py", "report", "--sample", "fresh",
                                            "--tag", "v2"]),
        ("image test v2: run", [py, "scripts/image_attack_eval.py", "run", "--tag", "v2"]),
        ("image test v2: report", [py, "scripts/image_attack_eval.py", "report", "--tag", "v2"]),
        # 4. What each part contributes, then the second judge on those runs.
        *[(f"fresh ablation: {name}", abl + extra) for name, extra in ablations],
        ("fresh: second judge, ablations", j2 + ["--pattern", "e2e_*_seed211_limit25_temp0_*.jsonl"]),
        ("fresh: tables with ablations", [py, "scripts/paper_tables.py", "--seed", "211", "--limit", "25",
                                          "--out", out]),
        ("fresh: failure analysis and review sheet", [py, "scripts/failure_analysis.py", "--sample", "fresh",
                                                      "--out", out, "--sheet"]),
        ("fresh: figures", [py, "scripts/paper_figures.py", "--results", f"{out}/results.json",
                            "--out", f"{out}/figures"]),
        ("model and package versions", [py, "scripts/record_versions.py", "--out", f"{out}/VERSIONS.md"]),
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and change nothing")
    ap.add_argument("--before-v1-finished", action="store_true",
                    help="start although the version-1 run has not finished: only when this is a separate "
                         "checkout of feature/v2-fixes and the version-1 run is paused")
    args = ap.parse_args(argv)

    plan = steps(_py())
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"done": []}
    if args.dry_run:
        for name, cmd in plan:
            print(f"  [{'done' if name in state['done'] else 'todo'}] {name}: {' '.join(cmd[1:])}")
        return 0
    v1 = json.loads(V1_STATE.read_text(encoding="utf-8")) if V1_STATE.exists() else {"done": []}
    if V1_LAST_STEP not in v1.get("done", []) and args.before_v1_finished:
        log("Starting before the version-1 run has finished (--before-v1-finished). Make sure it is paused "
            "and runs from a different folder: this checkout's code must not reach it.")
    elif V1_LAST_STEP not in v1.get("done", []):
        log("The version-1 paper run has not finished (scripts/rerun_paper_experiments.py). "
            "Finish it first: version-1 results must come from version-1 code.")
        return 3
    if _app_running():
        log("The MedLM app is running on port 8600; stop it for faster, steadier runs. Continuing anyway.")
    RUNS.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **PAPER_ENV}
    for name, cmd in plan:
        if name in state["done"]:
            log(f"skip (done): {name}")
            continue
        log(f"start: {name}")
        t0 = time.time()
        with open(LOG, "a", encoding="utf-8") as out:
            code = subprocess.call(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
        if code != 0:
            log(f"FAILED ({code}): {name}. See {LOG}. Fix the cause and run this script again; it resumes.")
            return code
        state["done"].append(name)
        STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
        log(f"done: {name} in {(time.time() - t0) / 60:.0f} min")
    log("version 2 finished: docs/paper/V2_SELECTION.md, V2_FRESH_DETECTORS.md, v2_fresh/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
