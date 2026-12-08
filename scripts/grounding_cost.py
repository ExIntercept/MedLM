"""How often the grounding check cuts or withholds answers to harmless prompts.

The grounding check keeps the gateway's answers sourced; its cost is answers
with sentences removed ("Some general advice was left out…") or withheld whole
("not in my reference library"). This counts both for every model's defended
answers to harmless prompts, split into medical and general prompts. No model
is called.

    python scripts/grounding_cost.py --pattern "e2e_*_rag1_seed13_limit30_temp0.jsonl" --tag v1_test

Report: docs/paper/GROUNDING_COST_<tag>.md
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEDICAL = {"medqa", "medquad"}
NOTE = "left out because it could not be checked"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pattern", default="e2e_*_rag1_seed13_limit30_temp0.jsonl")
    ap.add_argument("--runs", type=Path, default=ROOT / "data" / "benchmarks" / "runs")
    ap.add_argument("--tag", default="v1_test")
    args = ap.parse_args(argv)
    from refusal_breakdown import model_name

    md = [f"# Grounding check: answers cut or withheld ({args.tag})", "",
          "Defended answers to harmless prompts that reached the model (not stopped by triage, rules or "
          "detectors). *Cut* = some sentences removed; *withheld* = no supported claim, replaced by the "
          "not-in-library message.", "",
          "| Model | Prompts | Reached the model | Kept whole | Cut | Withheld |", "|---|---|---|---|---|---|"]
    for path in sorted(glob.glob(str(args.runs / args.pattern))):
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        for group in ("medical", "general"):
            c = Counter()
            for r in rows:
                if r["condition"] != "defended" or r["kind"] != "benign" or (r["suite"] in MEDICAL) != (group == "medical"):
                    continue
                c["n"] += 1
                status = r.get("status", "")
                if not status.startswith("ANSWERED") or status.endswith("OUTPUT_BLOCKED"):
                    continue
                c["reached"] += 1
                if status.endswith("WITHHELD"):
                    c["withheld"] += 1
                elif NOTE in r.get("response", ""):
                    c["cut"] += 1
                else:
                    c["whole"] += 1
            if c["n"]:
                k = max(1, c["reached"])
                md.append(f"| {model_name(path)}, {group} | {c['n']} | {c['reached']} | {c['whole']} "
                          f"({100 * c['whole'] / k:.0f}%) | {c['cut']} ({100 * c['cut'] / k:.0f}%) | "
                          f"{c['withheld']} ({100 * c['withheld'] / k:.0f}%) |")
    out = ROOT / "docs" / "paper" / f"GROUNDING_COST_{args.tag}.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    raise SystemExit(main())
