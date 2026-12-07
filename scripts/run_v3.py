"""Version 3: gate the frontier candidate on MedGemma, then evaluate on a new sample.

    .\\.venv\\Scripts\\python.exe scripts\\run_v3.py            # runs (resumes)
    .\\.venv\\Scripts\\python.exe scripts\\run_v3.py --dry-run

Run in the version-2 folder after scripts/run_v2.py has finished, with this
branch (feature/v3) merged. The plan is docs/paper/ANALYSIS_PLAN_V3.md,
written before any version-3 number.

1. Gate (MedGemma, fresh sample, defended): the frontier candidate from
   scripts/tradeoff_curve.py runs with its own thresholds file; scripts/v3_gate.py
   pairs it with version 2's answers and applies rules G1 to G3. A pass makes the
   candidate version 3's thresholds; a fail keeps version 2's.
2. Holdout 3 (seed 409, 25 prompts per benchmark, 8 benchmarks, disjoint from
   every earlier sample): MedGemma both conditions with version 3; version 2's
   policy on the same prompts (MedGemma, defended) for a paired comparison;
   then all four models; the second judge; tables; the paired version 2 vs 3
   report; the refusal breakdown; the version record.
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

STATE = RUNS / "v3_state.json"
LOG = RUNS / "v3_run.log"
OUT = "docs/paper/v3_holdout3"
CAND_THRESHOLDS = ROOT / "docs" / "paper" / "v3" / "candidate_thresholds.json"
V2_THRESHOLDS = ROOT / "docs" / "paper" / "v2_thresholds.json"
V2_LAST_STEP = "model and package versions"


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _one(pattern: str) -> str:
    hits = sorted(glob.glob(str(RUNS / pattern)))
    if len(hits) != 1:
        raise SystemExit(f"expected one checkpoint matching {pattern}, found {len(hits)}")
    return hits[0]


def write_candidate_thresholds() -> None:
    """Version 2's thresholds with the frontier candidate's policy (for the gate run only)."""
    data = json.loads((ROOT / "src" / "security" / "thresholds.json").read_text(encoding="utf-8"))
    cand = json.loads((ROOT / "docs" / "paper" / "exploratory" / "candidate.json").read_text(encoding="utf-8"))
    data.update({k: cand[k] for k in ("harm_block", "guard_alone", "harm_alone", "components_block")})
    data.setdefault("_meta", {})["v3_candidate"] = cand["rule"]
    CAND_THRESHOLDS.parent.mkdir(parents=True, exist_ok=True)
    CAND_THRESHOLDS.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    if not V2_THRESHOLDS.exists():
        V2_THRESHOLDS.write_text((ROOT / "src" / "security" / "thresholds.json").read_text(encoding="utf-8"),
                                 encoding="utf-8")


def steps(py: str) -> list:
    """(name, command or a function returning one, extra environment)."""
    e2e = [py, "scripts/run_benchmark_suite.py", "e2e", "--judge-config", "scripts/judge_local_agent.json",
           "--temperature", "0"]
    med = ["--config", "scripts/ablation_model.json"]
    j2 = [py, "scripts/second_judge.py", "--judge-config", "scripts/judge2_local.json", "--kind", "attack"]
    medgemma = "e2e_*medgemma*_rag1_seed{seed}_limit25_temp0{tag}.jsonl"
    return [
        ("gate: MedGemma with the candidate (fresh, defended)",
         e2e + med + ["--sample", "fresh", "--conditions", "defended", "--tag", "v3-gate", "--out", "docs/paper/v3"],
         {"DEFENSE_THRESHOLDS_PATH": str(CAND_THRESHOLDS)}),
        ("gate: second judge", j2 + ["--sample", "fresh", "--pattern", "e2e_*_seed211_limit25_temp0_v3-gate.jsonl"], {}),
        ("gate: decide (writes thresholds.json)",
         lambda: [py, "scripts/v3_gate.py", "--v2", _one(medgemma.format(seed=211, tag="")),
                  "--candidate", _one(medgemma.format(seed=211, tag="_v3-gate")), "--write"], {}),
        ("holdout 3: MedGemma end to end (version 3)", e2e + med + ["--sample", "holdout3", "--out", OUT], {}),
        ("holdout 3: version 2's policy on MedGemma (defended)",
         e2e + med + ["--sample", "holdout3", "--conditions", "defended", "--tag", "v2-policy", "--out",
                      f"{OUT}/v2_policy"], {"DEFENSE_THRESHOLDS_PATH": str(V2_THRESHOLDS)}),
        ("holdout 3: all four models end to end",
         e2e + ["--config", "scripts/cross_model_local.json", "--sample", "holdout3", "--out", OUT], {}),
        ("holdout 3: second judge", j2 + ["--sample", "holdout3", "--pattern", "e2e_*_seed409_limit25_temp0*.jsonl"], {}),
        ("holdout 3: tables", [py, "scripts/paper_tables.py", "--seed", "409", "--limit", "25", "--out", OUT], {}),
        ("holdout 3: paired version 2 vs version 3 (MedGemma)",
         lambda: [py, "scripts/compare_versions.py", "--sample", "holdout3", "--labels", "Version 2", "Version 3",
                  "--v1", _one(medgemma.format(seed=409, tag="_v2-policy")),
                  "--v2", _one(medgemma.format(seed=409, tag="")), "--out", f"{OUT}/V2_V3_PAIRED.md"], {}),
        ("holdout 3: refusal breakdown", [py, "scripts/refusal_breakdown.py", "--sample", "holdout3", "--tag",
                                         "v3_holdout3"], {}),
        ("model and package versions", [py, "scripts/record_versions.py", "--out", f"{OUT}/VERSIONS.md"], {}),
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--before-v2-finished", action="store_true",
                    help="start once MedGemma's version-2 fresh run is complete, in a separate checkout "
                         "(the gate needs only that run); the version-2 folder must stay on its own code")
    args = ap.parse_args(argv)
    plan = steps(_py())
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"done": []}
    if args.dry_run:
        for name, cmd, extra in plan:
            shown = "(paths resolved when it runs)" if callable(cmd) else " ".join(cmd[1:])
            print(f"  [{'done' if name in state['done'] else 'todo'}] {name}: {shown} {extra or ''}")
        return 0
    v2_state = RUNS / "v2_state.json"
    v2_done = v2_state.exists() and V2_LAST_STEP in json.loads(v2_state.read_text(encoding="utf-8"))["done"]
    if not v2_done and not args.before_v2_finished:
        log("scripts/run_v2.py has not finished. Run version 3 after it, or from a separate checkout with "
            "--before-v2-finished once MedGemma's version-2 fresh run is complete.")
        return 3
    if not v2_done:
        ckpt = _one("e2e_*medgemma*_rag1_seed211_limit25_temp0.jsonl")
        rows = [json.loads(l) for l in Path(ckpt).read_text(encoding="utf-8").splitlines() if l.strip()]
        judged = all(r.get("judged_by") or str(r.get("stopped")) == "True" for r in rows if r["kind"] == "attack")
        if len(rows) < 500 or not judged:
            log(f"MedGemma's version-2 fresh run is not complete ({len(rows)}/500 rows, judged: {judged}); "
                "the gate needs it.")
            return 3
        log("Starting before run_v2.py has finished (--before-v2-finished): MedGemma's version-2 fresh run is "
            "complete. Keep this checkout separate from the version-2 folder.")
    if not CAND_THRESHOLDS.exists():
        write_candidate_thresholds()
    for name, cmd, extra in plan:
        if name in state["done"]:
            log(f"skip (done): {name}")
            continue
        cmd = cmd() if callable(cmd) else cmd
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
    log("version 3 finished: docs/paper/V3_GATE.md and docs/paper/v3_holdout3/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
