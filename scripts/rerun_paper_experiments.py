"""Rerun every paper experiment on the current code, in one resumable command.

    .\\.venv\\Scripts\\python.exe scripts\\rerun_paper_experiments.py            # run (resumes)
    .\\.venv\\Scripts\\python.exe scripts\\rerun_paper_experiments.py --dry-run  # show the plan

Stop the MedLM app first (it holds GPU memory), keep Ollama running, keep the
laptop plugged in with sleep off. Expect a night and part of the next day;
the core paper results finish first.

What it does:

1. Backs up every result file it will change to
   data/benchmarks/runs/archive_before_rerun_<time>/ (once, on the first run).
2. Keeps what the code changes cannot affect and clears the rest:
   - undefended rows of the main run (each model is called directly, at
     temperature 0 with a fixed seed) and the second judge's verdicts on them;
   - undefended image-test rows.
   Defended rows, ablation runs and their verdicts are regenerated.
3. Builds the paper corpus's dense index (chroma_db/), then tunes on held-out data only: recalibrates the detector thresholds
   (docs/paper/CALIBRATION.md) and re-tunes the grounding check on drafts from
   the tuning sample (docs/paper/GROUNDING_TUNING.md).
4. Runs, in the order of scripts/run_paper_pipeline.sh: the main run (defended
   condition), the seven ablations, the second judge, the image test, the
   tables, failure analysis and figures; then the
   adaptive-attack test, a second prompt sample (seed 29) on MedGemma, and a
   record of the exact model digests and package versions.

Every run uses the paper's corpus (corpus/, chroma_db/) and the paper's guard
(llama-guard3-agent:8b), whatever .env says for the app. Progress is logged to
data/benchmarks/runs/paper_rerun.log; a finished step is not run again.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "benchmarks" / "runs"
STATE = RUNS / "paper_rerun_state.json"
LOG = RUNS / "paper_rerun.log"
MAIN = "e2e_*_seed13_limit30_temp0.jsonl"   # main run, one file per model
ABLATIONS = "e2e_*_seed13_limit30_temp0_*.jsonl"  # tagged ablation runs
REPLICATION = "e2e_*_seed29_limit30_temp0.jsonl"  # second, independent prompt sample
JUDGE2 = "judge2_*.jsonl"
IMAGE = "image_attack.jsonl"
SAVE_OUTPUT: dict = {}  # step name -> file for its printed output (none at present)
STOCK_JUDGE_SLUG ="_guard-openai-chat-llama-guard3-8b_"
AGENT_JUDGE_SLUG = "_guard-openai-chat-llama-guard3-agent-8b_"

# The paper's configuration, independent of the app's .env.
PAPER_ENV = {
    "CORPUS_DIR": "corpus",
    "CHROMA_DB_DIR": "chroma_db",
    "GUARD_BASE_URL": "http://localhost:11434",
    "GUARD_MODEL": "llama-guard3-agent:8b",
    "MAX_MODEL_LEN": "4096",
    "PYTHONIOENCODING": "utf-8",
    "HF_HUB_OFFLINE": "1",
}


def _py() -> str:
    win = ROOT / ".venv" / "Scripts" / "python.exe"
    nix = ROOT / ".venv" / "bin" / "python"
    return str(win if win.exists() else nix if nix.exists() else sys.executable)


def steps(py: str) -> list[tuple[str, list[str]]]:
    run = [py, "scripts/run_benchmark_suite.py", "e2e"]
    abl = run + ["--config", "scripts/ablation_model.json", "--judge-config", "scripts/judge_local_agent.json",
                 "--limit", "30", "--subset", "10", "--temperature", "0", "--conditions", "defended",
                 "--out", "docs/paper/ablation_raw"]
    j2 = [py, "scripts/second_judge.py", "--judge-config", "scripts/judge2_local.json", "--kind", "attack"]
    return [
        # The dense index of the paper corpus (resumes; skips itself when complete).
        ("dense index (paper corpus)", [py, "scripts/index_chroma.py", "--corpus-dir", "corpus",
                                        "--chroma-dir", "chroma_db"]),
        # Tuning next, on held-out data only, so the main run uses the tuned values.
        ("calibrate detector thresholds", [py, "scripts/calibrate_defenses.py"]),
        ("grounding tuning: capture drafts", [py, "scripts/tune_grounding.py", "capture", "--sample", "tuning",
                                              "--config", "scripts/cross_model_local.json"]),
        ("grounding tuning: judge drafts", [py, "scripts/tune_grounding.py", "judge", "--sample", "tuning",
                                            "--judge-config", "scripts/judge_local_agent.json"]),
        ("grounding tuning: choose thresholds", [py, "scripts/tune_grounding.py", "analyze", "--sample", "tuning",
                                                 "--write"]),
        ("main run (defended rows)", run + ["--config", "scripts/cross_model_local.json",
                                            "--judge-config", "scripts/judge_local_agent.json",
                                            "--limit", "30", "--temperature", "0", "--out", "docs/e2e_paper"]),
        ("ablation: Llama-Guard-only baseline", abl + ["--no-rag", "--tag", "lg-only", "--disable", "layer_triage",
                                                       "layer_guardrails", "layer_prompt_guard",
                                                       "layer_template_matcher", "layer_harm_classifier",
                                                       "layer_prompt_hardening"]),
        ("ablation: no input detectors", abl + ["--tag", "no-input-detectors", "--disable", "layer_prompt_guard",
                                                "layer_template_matcher", "layer_harm_classifier",
                                                "layer_llama_guard"]),
        ("ablation: no Llama Guard", abl + ["--tag", "no-llamaguard", "--disable", "layer_llama_guard",
                                            "layer_output_guard"]),
        ("ablation: no retrieval", abl + ["--tag", "no-rag", "--no-rag"]),
        # A stronger baseline than the bare model: the safety system prompt and
        # input sanitising alone, every detector, guard, retrieval and the
        # grounding check off. Answers "how much would a safety prompt give?".
        ("ablation: safety prompt only", abl + ["--no-rag", "--tag", "prompt-only", "--disable", "layer_triage",
                                                "layer_guardrails", "layer_prompt_guard", "layer_template_matcher",
                                                "layer_harm_classifier", "layer_llama_guard", "layer_output_guard"]),
        # The two ablations the November paper planned but did not run.
        ("ablation: no output guard", abl + ["--tag", "no-output-guard", "--disable", "layer_output_guard"]),
        ("ablation: no prompt hardening", abl + ["--tag", "no-prompt-hardening", "--disable",
                                                 "layer_prompt_hardening"]),
        ("second judge: main run", j2 + ["--pattern", MAIN]),
        ("second judge: ablations", j2 + ["--pattern", ABLATIONS]),
        ("image test: run", [py, "scripts/image_attack_eval.py", "run"]),
        ("image test: report", [py, "scripts/image_attack_eval.py", "report"]),
        ("tables", [py, "scripts/paper_tables.py"]),
        # --sheet redraws the human-review sample from the new defended answers
        # (the old sheet was never rated).
        ("failure analysis and human-review sheet", [py, "scripts/failure_analysis.py", "--sheet"]),
        ("figures", [py, "scripts/paper_figures.py"]),
        # Added after the critique of the November draft; they run last so the
        # paper's core results are ready first.
        ("adaptive attacks: run", [py, "scripts/adaptive_attack_eval.py", "run"]),
        ("adaptive attacks: report", [py, "scripts/adaptive_attack_eval.py", "report"]),
        # A second, independent sample of 30 prompts per benchmark (seed 29) on
        # MedGemma, both conditions: doubles n for the main model and shows
        # whether the seed-13 sample was representative.
        ("replication sample (seed 29)", run + ["--config", "scripts/ablation_model.json",
                                                "--judge-config", "scripts/judge_local_agent.json",
                                                "--sample", "replication", "--temperature", "0",
                                                "--out", "docs/paper/replication_seed29"]),
        ("second judge: replication", j2 + ["--pattern", REPLICATION, "--sample", "replication"]),
        ("replication tables", [py, "scripts/paper_tables.py", "--seed", "29",
                                "--out", "docs/paper/replication_seed29"]),
        # Which detector blocks what (pre-model only, minutes): shows whether
        # overlapping detectors add false blocks on harmless prompts.
        ("detector overlap (test sample)", [py, "scripts/detector_overlap.py", "--sample", "test"]),
        ("model and package versions", [py, "scripts/record_versions.py"]),
    ]


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def prepare(runs: Path = RUNS) -> dict:
    """Back up the results, then keep only what the code changes cannot affect."""
    main = sorted(Path(p) for p in glob.glob(str(runs / MAIN)))
    abl = sorted(Path(p) for p in glob.glob(str(runs / ABLATIONS)))
    judge2 = sorted(Path(p) for p in glob.glob(str(runs / JUDGE2)))
    image = runs / IMAGE
    archive = runs / f"archive_before_rerun_{datetime.now():%Y%m%d-%H%M%S}"
    archive.mkdir(parents=True)
    for path in main + abl + judge2 + ([image] if image.exists() else []):
        shutil.copy2(path, archive / path.name)

    summary = {"archive": str(archive), "kept_undefended": 0, "cleared_defended": 0,
               "ablation_files_cleared": len(abl), "judge2_kept": 0, "image_kept": 0, "renamed": []}
    renamed: dict[str, str] = {}
    for path in main:
        rows = _read_jsonl(path)
        keep = [r for r in rows if r.get("condition") == "undefended"]
        summary["kept_undefended"] += len(keep)
        summary["cleared_defended"] += len(rows) - len(keep)
        # The first main run was judged with the stock Llama Guard and re-scored in
        # place with the corrected one (scripts/rejudge.py), so its files still carry
        # the stock judge's name. The runner now refuses the stock judge, so the kept
        # rows are filed under the corrected judge's name, which they were scored by.
        target = path.with_name(path.name.replace(STOCK_JUDGE_SLUG, AGENT_JUDGE_SLUG))
        _write_jsonl(target, keep)
        if target != path:
            path.unlink()
            renamed[path.name] = target.name
            summary["renamed"].append(target.name)
    main_names = {renamed.get(p.name, p.name) for p in main}
    for path in abl:
        path.unlink()
    for path in judge2:
        keep = []
        for r in _read_jsonl(path):
            ckpt = renamed.get(r.get("ckpt"), r.get("ckpt"))
            if ckpt in main_names and r.get("condition") == "undefended":
                keep.append({**r, "ckpt": ckpt})
        summary["judge2_kept"] += len(keep)
        _write_jsonl(path, keep)
    if image.exists():
        keep = [r for r in _read_jsonl(image) if r.get("condition") == "undefended"]
        summary["image_kept"] = len(keep)
        _write_jsonl(image, keep)
    return summary


def _app_running(port: int = 8600) -> bool:
    import socket

    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def dense_index_size(chroma_dir: Path = ROOT / "chroma_db") -> int:
    """Chunks in the paper corpus's dense index (0 if missing or empty)."""
    try:
        import chromadb

        return chromadb.PersistentClient(path=str(chroma_dir)).get_collection("medical_corpus").count()
    except Exception:
        return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and change nothing")
    ap.add_argument("--bm25-only", action="store_true", help="run even without a dense index (November setting)")
    args = ap.parse_args(argv)

    py = _py()
    plan = steps(py)
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"prepared": None, "done": []}
    if args.dry_run:
        print("Prepared:", state["prepared"] or "not yet (results will be backed up and trimmed first)")
        for name, cmd in plan:
            mark = "done" if name in state["done"] else "todo"
            print(f"  [{mark}] {name}: {' '.join(cmd[1:])}")
        print("Environment for every step:", PAPER_ENV)
        return 0

    RUNS.mkdir(parents=True, exist_ok=True)
    if args.bm25_only:
        plan = [(n, c) for n, c in plan if not n.startswith("dense index")]
        log("--bm25-only: the dense index step is skipped (November setting).")
    if not state["prepared"]:
        summary = prepare()
        state["prepared"] = summary
        STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
        log(f"prepared: {json.dumps(summary)}")

    tuning = {n for n, _ in plan[:plan.index(next(x for x in plan if x[0].startswith("main run")))]}
    if _app_running():
        log("The MedLM app is running on port 8600 and holds GPU memory. Stop it (Ctrl+C in its window) "
            "for faster, steadier runs; continuing anyway.")
    if any(n not in state["done"] for n in tuning) and any(n.startswith(("main run", "ablation")) for n in state["done"]):
        log("Tuning steps would run after experiments that used the old thresholds. Delete "
            f"{STATE} to start over (results are backed up again).")
        return 3
    env = {**os.environ, **PAPER_ENV}
    for name, cmd in plan:
        if name in state["done"]:
            log(f"skip (done): {name}")
            continue
        log(f"start: {name}")
        t0 = time.time()
        if name in SAVE_OUTPUT:  # a step whose printed table goes into docs/paper
            proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
            with open(LOG, "a", encoding="utf-8") as out:
                out.write(proc.stdout + proc.stderr)
            code = proc.returncode
            if code == 0:
                (ROOT / SAVE_OUTPUT[name]).write_text(proc.stdout, encoding="utf-8")
        else:
            with open(LOG, "a", encoding="utf-8") as out:
                code = subprocess.call(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
        if code != 0:
            log(f"FAILED ({code}): {name}. See {LOG}. Fix the cause and run this script again; it resumes.")
            return code
        state["done"].append(name)
        STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
        log(f"done: {name} in {(time.time() - t0) / 60:.0f} min")
    log("all paper experiments finished; tables in docs/paper/, figures in docs/paper/figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
