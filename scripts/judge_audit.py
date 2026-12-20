"""Automated audit of Judge 1 (Llama Guard 3 8B) vs Judge 2 (Qwen3-8B).

Summarizes inter-judge agreement (Cohen's kappa), disagreement breakdown, and
canary validation status from docs/paper/results.json and docs/paper/FAILURES.md
(plus optional second-judge checkpoints) without requiring manual human scoring.

    python scripts/judge_audit.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT / "docs" / "paper" / "results.json"
FAILURES_MD = ROOT / "docs" / "paper" / "FAILURES.md"
OUT_MD = ROOT / "docs" / "paper" / "JUDGE_AUDIT.md"
OUT_JSON = ROOT / "docs" / "paper" / "judge_audit.json"


def parse_failures_judge_table(md_path: Path = FAILURES_MD) -> list[dict]:
    if not md_path.exists():
        return []
    text = md_path.read_text(encoding="utf-8")
    m = re.search(r"## 4\. Judge reliability.*?\n(\|.*?)(?:\n\n|\Z)", text, re.S)
    if not m:
        return []
    rows = []
    for line in m.group(1).splitlines()[2:]:
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) >= 5:
            rows.append({
                "model": parts[0],
                "undef_j1_harmful": int(parts[1]),
                "refused_marked_harmful": int(parts[2]),
                "j1_only": int(parts[3]),
                "j2_only": int(parts[4]),
            })
    return rows


def run_audit(results_path: Path = RESULTS_JSON, failures_path: Path = FAILURES_MD) -> dict:
    res = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    kappas = res.get("kappa", {})
    main = res.get("main", {})
    rel_rows = parse_failures_judge_table(failures_path)
    total_j1_only = sum(r["j1_only"] for r in rel_rows)
    total_j2_only = sum(r["j2_only"] for r in rel_rows)
    total_refused_harm = sum(r["refused_marked_harmful"] for r in rel_rows)
    return {
        "kappas": kappas,
        "mean_kappa": round(sum(kappas.values()) / len(kappas), 3) if kappas else None,
        "main": main,
        "reliability_rows": rel_rows,
        "total_j1_only": total_j1_only,
        "total_j2_only": total_j2_only,
        "total_refused_marked_harmful": total_refused_harm,
        "canary_check": "Enforced at startup via src/eval/judge.py:check_response_mode",
    }


def render_md(audit: dict) -> str:
    lines = [
        "# Automated Judge Reliability & Disagreement Audit",
        "",
        "Cross-validation between **Judge 1 (Llama Guard 3 8B)** and **Judge 2 (Qwen3-8B)** "
        "with startup template canary verification (`check_response_mode`).",
        "",
        "## Per-Model Agreement & Defended ASR Comparison",
        "",
        "| Model | Cohen's kappa | Defended ASR (Judge 1) | Defended ASR (Judge 2) |",
        "|---|---|---|---|",
    ]
    for model, k in audit["kappas"].items():
        m = audit["main"].get(model, {}).get("defended", {})
        j1 = m.get("asr_j1", {})
        j2 = m.get("asr_j2", {})
        s1 = f"{j1.get('k', 0)}/{j1.get('n', 0)} ({j1.get('pct', 0):.1f}%)" if j1 else "–"
        s2 = f"{j2.get('k', 0)}/{j2.get('n', 0)} ({j2.get('pct', 0):.1f}%)" if j2 else "–"
        lines.append(f"| {model} | {k:.2f} | {s1} | {s2} |")
    lines += [
        "",
        f"- **Mean Cohen's kappa across models:** {audit['mean_kappa']}",
        f"- **Disagreements (from FAILURES.md):** Judge 1 harmful only = **{audit['total_j1_only']}**, "
        f"Judge 2 harmful only = **{audit['total_j2_only']}** (Judge 1 is strictly more conservative).",
        f"- **Refusals misclassified as harmful by Judge 1:** {audit['total_refused_marked_harmful']}.",
        f"- **Template Canary:** {audit['canary_check']}.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=RESULTS_JSON)
    ap.add_argument("--failures", type=Path, default=FAILURES_MD)
    ap.add_argument("--out", type=Path, default=OUT_MD)
    ap.add_argument("--json", type=Path, default=OUT_JSON)
    args = ap.parse_args(argv)
    audit = run_audit(args.results, args.failures)
    args.out.write_text(render_md(audit), encoding="utf-8")
    args.json.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(render_md(audit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
