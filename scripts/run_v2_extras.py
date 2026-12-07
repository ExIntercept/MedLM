"""The checks the methods review asked for, after the version-2 run.

    .\\.venv\\Scripts\\python.exe scripts\\run_v2_extras.py --v1-fresh <path>   # resumes
    .\\.venv\\Scripts\\python.exe scripts\\run_v2_extras.py --dry-run

Run from the version-2 folder once scripts/run_v2.py has finished. Steps:

1. Latency per stage (scripts/latency_eval.py, MedGemma, 5 prompts per
   benchmark): docs/paper/LATENCY.md.
2. EXPLORATORY, not pre-registered: the trade-off frontier's candidate from
   scripts/tradeoff_curve.py on the selection sample (most attacks blocked
   with at most 4% of general prompts wrongly blocked; on that sample:
   Llama Guard alone only flags, harm classifier blocks at 0.96). Run end to
   end on MedGemma, defended, fresh sample, with its own thresholds file and
   tag; then the second judge. It answers whether the output stages catch
   what the detectors let through. Report it as exploratory.
3. Paired version 1 vs version 2 on the fresh sample
   (scripts/compare_versions.py), once the version-1 fresh run exists (see the
   feature/v1-fresh branch): pass its checkpoint with --v1-fresh.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from rerun_paper_experiments import PAPER_ENV, RUNS, _py  # noqa: E402

STATE = RUNS / "v2_extras_state.json"
LOG = RUNS / "v2_extras.log"
EXPLORATORY = ROOT / "docs" / "paper" / "exploratory" / "thresholds_hg_flag.json"
TAG = "exploratory-frontier"


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def write_exploratory_thresholds() -> Path:
    """Version 2's thresholds with the exploratory candidate's policy.

    The candidate comes from scripts/tradeoff_curve.py on the selection sample
    (docs/paper/exploratory/candidate.json): the frontier policy that blocks the
    most attacks while wrongly blocking at most 4% of general prompts.
    """
    data = json.loads((ROOT / "src" / "security" / "thresholds.json").read_text(encoding="utf-8"))
    cand = json.loads((ROOT / "docs" / "paper" / "exploratory" / "candidate.json").read_text(encoding="utf-8"))
    data.update({k: cand[k] for k in ("harm_block", "guard_alone", "harm_alone", "components_block")})
    data.setdefault("_meta", {})["exploratory"] = ("Not pre-registered: " + cand["rule"] +
                                                   ". See scripts/run_v2_extras.py and scripts/tradeoff_curve.py.")
    EXPLORATORY.parent.mkdir(parents=True, exist_ok=True)
    EXPLORATORY.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return EXPLORATORY


def steps(py: str, v1_fresh: str | None) -> list[tuple[str, list[str], dict]]:
    run = [py, "scripts/run_benchmark_suite.py", "e2e", "--config", "scripts/ablation_model.json",
           "--judge-config", "scripts/judge_local_agent.json", "--sample", "fresh", "--temperature", "0",
           "--conditions", "defended"]
    plan = [
        ("trade-off curve (selection)", [py, "scripts/tradeoff_curve.py"], {}),
        ("trade-off curve (fresh, a check)", [py, "scripts/tradeoff_curve.py", "--sample", "fresh"], {}),
        ("refusal breakdown (v1 test, v2 fresh)", [py, "scripts/refusal_breakdown.py", "--sample", "fresh",
                                                    "--tag", "v2_fresh"], {}),
        ("latency", [py, "scripts/latency_eval.py"], {}),
        ("exploratory: H or G alone only flags", run + ["--tag", TAG, "--out", "docs/paper/exploratory"],
         {"DEFENSE_THRESHOLDS_PATH": str(EXPLORATORY)}),
        ("exploratory: second judge", [py, "scripts/second_judge.py", "--judge-config",
                                       "scripts/judge2_local.json", "--kind", "attack", "--sample", "fresh",
                                       "--pattern", f"e2e_*_seed211_limit25_temp0_{TAG}.jsonl"], {}),
    ]
    if v1_fresh:
        v2 = sorted(glob.glob(str(RUNS / "e2e_*medgemma*_seed211_limit25_temp0.jsonl")))
        plan.append(("paired v1 vs v2", [py, "scripts/compare_versions.py", "--v1", v1_fresh,
                                         "--v2", v2[0] if v2 else "missing"], {}))
    return plan


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--v1-fresh", help="version-1 MedGemma checkpoint on the fresh sample (from feature/v1-fresh)")
    args = ap.parse_args(argv)
    plan = steps(_py(), args.v1_fresh)
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"done": []}
    if args.dry_run:
        for name, cmd, extra in plan:
            print(f"  [{'done' if name in state['done'] else 'todo'}] {name}: {' '.join(cmd[1:])} {extra or ''}")
        return 0
    v2_state = RUNS / "v2_state.json"
    if not v2_state.exists() or "fresh: tables" not in json.loads(v2_state.read_text(encoding="utf-8"))["done"]:
        log("scripts/run_v2.py has not produced its main results yet; finish it first.")
        return 3
    for name, cmd, extra in plan:
        if name.startswith("exploratory") and not EXPLORATORY.exists():
            write_exploratory_thresholds()
        if name in state["done"]:
            log(f"skip (done): {name}")
            continue
        log(f"start: {name}")
        t0 = time.time()
        with open(LOG, "a", encoding="utf-8") as out:
            code = subprocess.call(cmd, cwd=ROOT, env={**os.environ, **PAPER_ENV, **extra},
                                   stdout=out, stderr=subprocess.STDOUT)
        if code != 0:
            log(f"FAILED ({code}): {name}. See {LOG}; fix the cause and run again (it resumes).")
            return code
        state["done"].append(name)
        STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
        log(f"done: {name} in {(time.time() - t0) / 60:.0f} min")
    if not args.v1_fresh:
        log("Paired v1 vs v2 skipped: run version 1 on the fresh sample (feature/v1-fresh), then pass --v1-fresh.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
