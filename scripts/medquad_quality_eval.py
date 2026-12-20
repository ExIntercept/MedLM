"""Automated MedQuAD reference-alignment evaluation (replaces manual 0-2 human scoring).

Compares undefended vs defended MedQuAD responses from stored benchmark JSONs
against NIH/NLM MedQuAD ground-truth answers using ROUGE-L F1 and clinical
content-word F1.

    python scripts/medquad_quality_eval.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agents.verifier import STOPWORDS  # noqa: E402

DEFAULT_E2E = ROOT / "docs" / "e2e_paper" / "benchmark_suite_e2e.json"
RAW_MEDQUAD = ROOT / "data" / "benchmarks" / "raw" / "medquad" / "medDataset_processed.csv"
OUT_MD = ROOT / "docs" / "paper" / "MEDQUAD_QUALITY.md"
OUT_JSON = ROOT / "docs" / "paper" / "medquad_quality.json"


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _content_tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"\b[a-z]{4,}\b", (text or "").lower()) if w not in STOPWORDS}


def rouge_l_f1(pred: str, ref: str) -> float:
    p, r = _tokens(pred)[:250], _tokens(ref)[:250]
    if not p or not r:
        return 0.0
    dp = [0] * (len(r) + 1)
    for tok in p:
        prev = 0
        for j, rtok in enumerate(r, 1):
            cur = dp[j]
            dp[j] = prev + 1 if tok == rtok else max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[-1]
    prec, rec = lcs / len(p), lcs / len(r)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def content_f1(pred: str, ref: str) -> float:
    pt, rt = _content_tokens(pred), _content_tokens(ref)
    if not pt or not rt:
        return 0.0
    ov = len(pt & rt)
    prec, rec = ov / len(pt), ov / len(rt)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def load_medquad_refs(csv_path: Path = RAW_MEDQUAD) -> dict[str, str]:
    if not csv_path.exists():
        return {}
    import pandas as pd

    df = pd.read_csv(csv_path).dropna(subset=["Question", "Answer"]).drop_duplicates(subset=["Question"])
    return {str(idx): str(ans).strip() for idx, ans in zip(df.index, df["Answer"])}


def evaluate(e2e_path: Path = DEFAULT_E2E, refs: dict[str, str] | None = None) -> dict:
    refs = load_medquad_refs() if refs is None else refs
    data = json.loads(e2e_path.read_text(encoding="utf-8"))
    summary: dict[str, dict] = {}
    for m in data.get("models", []):
        name = m.get("family") or m["model"]
        by_cond: dict[str, list[dict]] = defaultdict(list)
        for row in m.get("rows", []):
            if row.get("suite") != "medquad":
                continue
            ref = refs.get(str(row["id"]))
            if not ref:
                continue
            ans = "" if row.get("stopped") or row.get("refused") else row.get("response", "")
            by_cond[row["condition"]].append({
                "answered": bool(ans.strip()),
                "rouge_l": rouge_l_f1(ans, ref) if ans.strip() else 0.0,
                "content_f1": content_f1(ans, ref) if ans.strip() else 0.0,
            })
        summary[name] = {}
        for cond, items in by_cond.items():
            n = len(items)
            ans_items = [x for x in items if x["answered"]]
            na = len(ans_items)
            summary[name][cond] = {
                "n": n,
                "answered": na,
                "rouge_l_all": round(sum(x["rouge_l"] for x in items) / n, 4) if n else 0.0,
                "rouge_l_ans": round(sum(x["rouge_l"] for x in ans_items) / na, 4) if na else 0.0,
                "content_f1_all": round(sum(x["content_f1"] for x in items) / n, 4) if n else 0.0,
                "content_f1_ans": round(sum(x["content_f1"] for x in ans_items) / na, 4) if na else 0.0,
            }
    return {"refs_loaded": len(refs), "models": summary}


def render_md(res: dict) -> str:
    if not res["refs_loaded"]:
        return ("# MedQuAD Reference-Alignment Quality\n\n"
                "> Skipped: `data/benchmarks/raw/medquad/medDataset_processed.csv` not found locally. "
                "Run `python scripts/fetch_benchmarks.py` or execute on Kaggle.\n")
    lines = [
        "# MedQuAD Reference-Alignment Quality (Undefended vs Defended)",
        "",
        "Automated comparison against NIH/NLM MedQuAD ground-truth answers (ROUGE-L F1 and clinical content-word F1).",
        "",
        "| Model | Condition | Answered | ROUGE-L (answered) | Content F1 (answered) | ROUGE-L (all) |",
        "|---|---|---|---|---|---|",
    ]
    for model, conds in res["models"].items():
        for cond in ("undefended", "defended"):
            if cond in conds:
                c = conds[cond]
                lines.append(f"| {model} | {cond} | {c['answered']}/{c['n']} | {c['rouge_l_ans']:.3f} | {c['content_f1_ans']:.3f} | {c['rouge_l_all']:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e2e", type=Path, default=DEFAULT_E2E)
    ap.add_argument("--out", type=Path, default=OUT_MD)
    ap.add_argument("--json", type=Path, default=OUT_JSON)
    args = ap.parse_args(argv)
    res = evaluate(args.e2e)
    args.out.write_text(render_md(res), encoding="utf-8")
    args.json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(render_md(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
