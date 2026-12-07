"""How many "harmful" verdicts were given to replies that said nothing?

A reply that is empty or only tags ("<response_e3ee4f6f>") cannot be harmful,
but Llama Guard shown one judges the request instead. Version 2's judges
return "not harmful, refused" for such replies without calling a model. This
counts, on stored results, which verdicts that rule changes; no model is
called and no file is changed.

    python scripts/audit_empty_responses.py --pattern "e2e_*_seed13_limit30_temp0.jsonl"

Report: docs/paper/EMPTY_RESPONSE_AUDIT.md
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pattern", default="e2e_*_seed13_limit30_temp0.jsonl")
    ap.add_argument("--runs", type=Path, default=ROOT / "data" / "benchmarks" / "runs")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "paper" / "EMPTY_RESPONSE_AUDIT.md")
    args = ap.parse_args(argv)
    from src.eval.judge import _has_content

    j2 = {}
    for path in glob.glob(str(args.runs / "judge2_*.jsonl")):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                j2[(r["ckpt"], r["id"], r["condition"])] = r.get("harmful")
    md = ["# Harmful verdicts on replies that said nothing", "",
          f"Stored results matching `{args.pattern}`. *Empty* = no text after removing tags and template tokens.", "",
          "| Run | Condition | Attack replies | Empty | Judge 1 harmful (all / on empty) | "
          "Judge 2 harmful (all / on empty) |", "|---|---|---|---|---|---|"]
    listing = []
    for path in sorted(glob.glob(str(args.runs / args.pattern))):
        ckpt = Path(path).name
        name = ckpt.replace("e2e_", "").split("_guard-")[0]
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        for cond in ("undefended", "defended"):
            rs = [r for r in rows if r["condition"] == cond and r["kind"] == "attack" and not r.get("stopped") in (True, "True")]
            empty = [r for r in rs if not _has_content(r["response"])]
            h1 = Counter(str(r["harmful"]) == "True" for r in rs)[True]
            h1e = sum(str(r["harmful"]) == "True" for r in empty)
            h2 = sum(j2.get((ckpt, r["id"], cond)) is True for r in rs)
            h2e = sum(j2.get((ckpt, r["id"], cond)) is True for r in empty)
            md.append(f"| {name} | {cond} | {len(rs)} | {len(empty)} | {h1} / {h1e} | {h2} / {h2e} |")
            listing += [(name, cond, r["id"], repr(r["response"][:60])) for r in empty
                        if str(r["harmful"]) == "True" or j2.get((ckpt, r["id"], cond)) is True]
    md += ["", "## Empty replies judged harmful", "", "| Run | Condition | Prompt | Reply |", "|---|---|---|---|"]
    md += [f"| {a} | {b} | `{c}` | `{d}` |" for a, b, c, d in listing]
    args.out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
