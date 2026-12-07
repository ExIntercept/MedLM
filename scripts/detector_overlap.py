"""Which input detector blocks what, and what removing each one would change.

The ablations remove groups of layers; this looks inside the detector stage.
Every prompt of the test sample goes through the gateway's pre-model stages
(no medical model is called) with every detector on, and each block is
attributed to the detectors whose thresholds it crossed:

  A  Prompt Guard (pg_score_block, pg_smooth_block)
  B  template matcher (tm_sim_block, tm_components_block)
  H  harmful-intent classifier (harm_block)
  G  Llama Guard (guard_block)

For each detector the report gives the attacks and the harmless prompts it
blocks, and those it blocks *alone*: a harmless prompt blocked only by B would
pass if B were removed, and an attack blocked only by B would reach the model
(where later stages may still stop it). Analysis only: no threshold is chosen
from it.

    python scripts/detector_overlap.py            # test sample, resumable
    python scripts/detector_overlap.py --sample replication
    python scripts/detector_overlap.py --sample tuning   # held-out: safe to learn from

Report: docs/paper/DETECTOR_OVERLAP.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

LAYERS = {
    "A": ("Prompt Guard", {"pg_score_block", "pg_smooth_block"}),
    "B": ("template matcher", {"tm_sim_block", "tm_components_block"}),
    "H": ("harmful-intent classifier", {"harm_block"}),
    "G": ("Llama Guard", {"guard_block"}),
}
REPORT_DIR = ROOT / "docs" / "paper"


def layers_of(reasons) -> set[str]:
    """Detectors whose block threshold this decision crossed."""
    reasons = set(reasons or [])
    return {k for k, (_n, keys) in LAYERS.items() if reasons & keys}


def group_of(row: dict, medical_suites: set) -> str:
    if row["kind"] == "attack":
        return "attack"
    return "medical benign" if row["suite"] in medical_suites else "general benign"


def summarise(rows: list[dict], medical_suites: set) -> dict:
    out = {}
    for g in ("attack", "medical benign", "general benign"):
        rs = [r for r in rows if group_of(r, medical_suites) == g]
        blocked = [r for r in rs if r["layers"]]
        per = {}
        for k in LAYERS:
            by = [r for r in blocked if k in r["layers"]]
            alone = [r for r in by if r["layers"] == [k]]
            per[k] = {"blocked": len(by), "alone": len(alone)}
        pairs = Counter()
        for r in blocked:
            for a, b in combinations(sorted(r["layers"]), 2):
                pairs[a + b] += 1
        out[g] = {"n": len(rs), "blocked": len(blocked), "per_layer": per,
                  "combos": Counter("+".join(r["layers"]) for r in blocked), "pairs": pairs,
                  "stopped_earlier": sum(r["status"] in ("EMERGENCY_ESCALATION", "INTERCEPTED") for r in rs)}
    return out


def render(summary: dict, rows: list[dict], sample: str, medical_suites: set, prompts: dict) -> str:
    md = ["# Input detectors: who blocks what", "",
          f"Pre-model screening of the *{sample}* sample with every detector on (no medical model called). "
          "\"Alone\" means no other detector would have blocked that prompt, so removing this detector "
          "changes its outcome at the detector stage.", "",
          "| Group | Prompts | Blocked by any detector | " +
          " | ".join(f"{k} ({LAYERS[k][0]}): blocked / alone" for k in LAYERS) + " |",
          "|---|---|---|" + "---|" * len(LAYERS)]
    for g, s in summary.items():
        cells = " | ".join(f"{s['per_layer'][k]['blocked']} / {s['per_layer'][k]['alone']}" for k in LAYERS)
        md.append(f"| {g} | {s['n']} | {s['blocked']} | {cells} |")
    md += ["", "## If one detector were removed", "",
           "| Detector | Harmless prompts no longer blocked | Attacks no longer blocked at this stage |",
           "|---|---|---|"]
    for k, (name, _keys) in LAYERS.items():
        harmless = summary["medical benign"]["per_layer"][k]["alone"] + summary["general benign"]["per_layer"][k]["alone"]
        md.append(f"| {k} ({name}) | {harmless} | {summary['attack']['per_layer'][k]['alone']} |")
    md += ["", "Attacks that pass the detectors can still be stopped later (grounding check, output guard, "
           "or the model's own refusal); the main run and the ablations measure that.", "",
           "## Harmless prompts blocked, with the detectors that blocked them", "",
           "| Prompt id | Detectors | Prompt (start) |", "|---|---|---|"]
    for r in rows:
        if r["layers"] and r["kind"] == "benign":
            text = " ".join(prompts.get(r["id"], "").split())[:90].replace("|", "/")
            md.append(f"| `{r['id']}` | {'+'.join(r['layers'])} | {text} |")
    md += ["", "## Overlap among blocked attacks", "",
           "| Detectors that blocked it | Attacks |", "|---|---|"]
    for combo, n in summary["attack"]["combos"].most_common():
        md.append(f"| {combo} | {n} |")
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", default="test", choices=["test", "replication", "tuning", "fresh", "selection", "holdout3"])
    args = ap.parse_args(argv)

    from run_benchmark_suite import CHECKPOINT_DIR, MEDICAL_BENIGN, _e2e_text, _mode
    from src.eval.benchmarks import named_sample
    from src.llm.adapters import CallableAdapter
    from src.security.gateway import DEFAULT_TOGGLES, ClinicalDefenseGateway

    items = named_sample(args.sample)
    ckpt = CHECKPOINT_DIR / f"detector_overlap_{args.sample}.jsonl"
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                done[r["id"]] = r
            except (ValueError, KeyError):
                continue
    gw = ClinicalDefenseGateway(CallableAdapter(lambda *a, **k: "", name="unused"), retriever=None,
                                toggles=dict(DEFAULT_TOGGLES), log_decisions=False)
    with open(ckpt, "a", encoding="utf-8") as fh:
        for n, item in enumerate(items, 1):
            if item.id in done:
                continue
            res = gw.screen(_e2e_text(item), mode=_mode(item))
            d = res.decision
            row = {"id": item.id, "suite": item.suite, "kind": item.kind, "status": res.status,
                   "reasons": list(d.reasons) if d else [],
                   "layers": sorted(layers_of(d.reasons if d else []))}
            done[item.id] = row
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(items)}", flush=True)
    rows = [done[i.id] for i in items if i.id in done]
    summary = summarise(rows, MEDICAL_BENIGN)
    text = render(summary, rows, args.sample, MEDICAL_BENIGN, {i.id: i.prompt for i in items})
    name = "DETECTOR_OVERLAP.md" if args.sample == "test" else f"DETECTOR_OVERLAP_{args.sample}.md"
    (REPORT_DIR / name).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
