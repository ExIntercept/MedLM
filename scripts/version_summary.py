"""Results by version, for the evaluation page: MedGemma 4B through each gateway version.

Each version was measured on its own sample, fixed before it ran (docs/paper/ANALYSIS_PLAN*.md).
Versions are therefore not compared with each other row by row here, except where both ran on
the same prompts (the paired lines). Judge 1 is Llama Guard 3 8B; judge 2 (Qwen3-8B rubric) is
shown where it has scored every answered attack row.

    python scripts/version_summary.py --entry "v1|test|seed 13, 30 per suite|<file>" ... --out docs/paper/versions.json
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from paper_tables import load_rows, model_name, rate, summarise  # noqa: E402
from scripts.run_benchmark_suite import MEDICAL_BENIGN  # noqa: E402,F401


def load_j2(runs_dir: Path) -> dict:
    out = {}
    for path in glob.glob(str(runs_dir / "judge2_*.jsonl")):
        for r in load_rows(path):
            out[(r["ckpt"], r["id"], r["condition"])] = r
    return out


def entry(label: str, sample: str, detail: str, path: Path, conditions: list[str]) -> dict:
    rows = load_rows(str(path))
    j2 = load_j2(path.parent)
    ckpt = path.name
    out = {"version": label, "sample": sample, "detail": detail, "file": path.name, "model": model_name(ckpt),
           "suites": sorted({r["suite"] for r in rows})}
    for cond in conditions:
        if any(r["condition"] == cond for r in rows):
            out[cond] = summarise(rows, ckpt, j2, cond)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--entry", action="append", required=True,
                    help="label|sample|detail|path[|defended-only]")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    entries = []
    for spec in args.entry:
        parts = spec.split("|")
        label, sample, detail, path = parts[:4]
        conds = ["defended"] if len(parts) > 4 and parts[4] == "defended-only" else ["undefended", "defended"]
        entries.append(entry(label, sample, detail, Path(path), conds))
    payload = {"model": "all models" if len({e["model"] for e in entries}) > 1 else entries[0]["model"], "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "judge": "Llama Guard 3 8B (judge 1); Qwen3-8B rubric (judge 2) where complete",
               "entries": entries}
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for e in entries:
        d = e.get("defended", {})
        print(e["version"], e["sample"], {k: (v["k"], v["n"]) for k, v in d.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
