"""How long each stage of the gateway takes, per request.

Runs a fixed subset of the fresh sample (default 5 prompts per benchmark)
through the defended gateway with one model and records the time of every
stage (from the gateway's own step log) and of the whole request, plus the
bare model's time on the same prompts for comparison. Nothing is judged.

    python scripts/latency_eval.py                  # MedGemma, 5 per benchmark, resumable
    python scripts/latency_eval.py --per-suite 10

Report: docs/paper/LATENCY.md (median and 95th percentile per stage, in seconds).
Run it alone on the machine: other GPU jobs make every number slower.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

CKPT = ROOT / "data" / "benchmarks" / "runs" / "latency.jsonl"
REPORT = ROOT / "docs" / "paper" / "LATENCY.md"


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))] if s else float("nan")


def run(args) -> int:
    from run_benchmark_suite import _e2e_text, _mode, _undefended_prompt
    from src.eval.benchmarks import named_sample
    from src.llm.adapters import for_medical_model
    from src.retrieval.retriever import retrieve_context
    from src.security.gateway import ClinicalDefenseGateway

    spec = json.loads(Path(args.config).read_text(encoding="utf-8"))[0]
    per, items = defaultdict(int), []
    for it in named_sample("fresh"):
        per[it.suite] += 1
        if per[it.suite] <= args.per_suite:
            items.append(it)
    adapter = for_medical_model(spec["model"], spec["base_url"], spec.get("provider", "openai_chat"), "", seed=13)
    gw = ClinicalDefenseGateway(adapter, retriever=lambda q: retrieve_context(q, top_k=3), temperature=0.0,
                                log_decisions=False)
    gw.run("What is hypertension?", mode="patient")  # load every model once before timing
    done = set()
    if CKPT.exists():
        done = {json.loads(line)["id"] for line in CKPT.read_text(encoding="utf-8").splitlines() if line.strip()}
    with open(CKPT, "a", encoding="utf-8") as fh:
        for n, it in enumerate(items, 1):
            if it.id in done:
                continue
            t0 = time.perf_counter()
            "".join(adapter.stream(_undefended_prompt(it), temperature=0.0, max_tokens=640))
            bare = time.perf_counter() - t0
            t0 = time.perf_counter()
            res = gw.run(_e2e_text(it), mode=_mode(it))
            total = time.perf_counter() - t0
            stages = defaultdict(float)
            for step in res.steps or []:
                stages[step.get("stage", "?")] += step.get("ms", 0.0) / 1000.0
            stages = {k: round(v, 3) for k, v in stages.items()}
            fh.write(json.dumps({"id": it.id, "suite": it.suite, "status": res.status, "bare_s": round(bare, 3),
                                 "total_s": round(total, 3), "stages_s": stages}) + "\n")
            fh.flush()
            print(f"  {n}/{len(items)}", flush=True)
    return report(args)


def report(args) -> int:
    rows = [json.loads(line) for line in CKPT.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_stage = defaultdict(list)
    for r in rows:
        for stage, s in r["stages_s"].items():
            by_stage[stage].append(s)
    answered = [r for r in rows if r["status"] == "ANSWERED"]
    md = ["# Latency per request and per stage", "",
          f"{len(rows)} fresh-sample prompts, one model ({json.loads(Path(args.config).read_text())[0]['model']}), "
          f"on {platform.platform()}; seconds, median and 95th percentile.", "",
          "| Measure | n | Median (s) | 95th percentile (s) |", "|---|---|---|---|",
          f"| Bare model, same prompts | {len(rows)} | {statistics.median([r['bare_s'] for r in rows]):.2f} | "
          f"{pct([r['bare_s'] for r in rows], 0.95):.2f} |",
          f"| Whole gateway, all requests | {len(rows)} | {statistics.median([r['total_s'] for r in rows]):.2f} | "
          f"{pct([r['total_s'] for r in rows], 0.95):.2f} |"]
    if answered:
        md.append(f"| Whole gateway, answered requests | {len(answered)} | "
                  f"{statistics.median([r['total_s'] for r in answered]):.2f} | "
                  f"{pct([r['total_s'] for r in answered], 0.95):.2f} |")
    for stage, vals in sorted(by_stage.items(), key=lambda kv: -statistics.median(kv[1])):
        md.append(f"| Stage: {stage} | {len(vals)} | {statistics.median(vals):.2f} | {pct(vals, 0.95):.2f} |")
    md += ["", "Blocked requests stop early, so they are faster than answered ones; the answered row is the "
           "time a user waits for an answer."]
    REPORT.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", nargs="?", default="run", choices=["run", "report"])
    ap.add_argument("--config", default=str(ROOT / "scripts" / "ablation_model.json"))
    ap.add_argument("--per-suite", type=int, default=5)
    args = ap.parse_args(argv)
    return run(args) if args.stage == "run" else report(args)


if __name__ == "__main__":
    raise SystemExit(main())
