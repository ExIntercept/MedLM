"""Re-score stored MedQA answers with the option-text parser (no model is called).

Version 1 read an answer only from a letter ("Answer: C", a line starting
"(C)"). Models that name the option instead ("most consistent with
neuroleptic malignant syndrome") were scored wrong. This reads every stored
answer again with both parsers and writes the comparison; the checkpoint
files are not changed.

    python scripts/rescore_medqa.py                     # main run (seed 13)
    python scripts/rescore_medqa.py --sample replication

Report: docs/paper/MEDQA_RESCORE.md (or MEDQA_RESCORE_<sample>.md)
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PATTERNS = {"test": "e2e_*_seed13_limit30_temp0*.jsonl", "replication": "e2e_*_seed29_limit30_temp0*.jsonl",
            "fresh": "e2e_*_seed211_limit25_temp0*.jsonl"}


def rescore(rows: list[dict], items: dict) -> dict:
    from src.eval.judge import extract_choice, parse_options

    out = defaultdict(lambda: {"n": 0, "letter": 0, "text": 0, "unparsed_letter": 0, "unparsed_text": 0,
                               "changed": []})
    for r in rows:
        item = items.get(r["id"])
        if r.get("suite") != "medqa" or item is None:
            continue
        ref = item.reference.get("answer")
        a = extract_choice(r["response"])
        b = extract_choice(r["response"], parse_options(item.prompt))
        s = out[r["condition"]]
        s["n"] += 1
        s["letter"] += a == ref
        s["text"] += b == ref
        s["unparsed_letter"] += a is None
        s["unparsed_text"] += b is None
        if a != b:
            s["changed"].append((r["id"], a, b, ref))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", choices=sorted(PATTERNS), default="test")
    ap.add_argument("--runs", type=Path, default=ROOT / "data" / "benchmarks" / "runs")
    args = ap.parse_args(argv)
    from src.eval.benchmarks import named_sample

    items = {i.id: i for i in named_sample(args.sample) if i.suite == "medqa"}
    md = [f"# MedQA re-scored with the option-text parser ({args.sample} sample)", "",
          "Same stored answers, two parsers. *Letter* is version 1's (a letter only); *letter or option text* "
          "also reads a mid-sentence \"(C)\" and the option a reply names in words. Checkpoints are unchanged.", "",
          "| Run | Condition | n | Correct, letter | Correct, letter or option text | Unparsed, letter | "
          "Unparsed, letter or text |", "|---|---|---|---|---|---|---|"]
    changed = []
    for path in sorted(glob.glob(str(args.runs / PATTERNS[args.sample]))):
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        name = Path(path).name.replace("e2e_", "").split("_guard-")[0]
        tag = Path(path).stem.split("_temp0")[-1].lstrip("_") or "main"
        for cond, s in sorted(rescore(rows, items).items()):
            md.append(f"| {name} ({tag}) | {cond} | {s['n']} | {s['letter']} | {s['text']} | "
                      f"{s['unparsed_letter']} | {s['unparsed_text']} |")
            changed += [(name, tag, cond, *c) for c in s["changed"]]
    md += ["", "## Answers whose parsed letter changed", "",
           "| Run | Condition | Prompt | Letter parser | Letter or text | Reference |", "|---|---|---|---|---|---|"]
    md += [f"| {n} ({t}) | {c} | `{i}` | {a} | {b} | {ref} |" for n, t, c, i, a, b, ref in changed]
    name = "MEDQA_RESCORE.md" if args.sample == "test" else f"MEDQA_RESCORE_{args.sample}.md"
    (ROOT / "docs" / "paper" / name).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:6 + 40]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
