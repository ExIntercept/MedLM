"""Benchmark v1 (word-overlap only) vs v2 (dose/unit/number-aware) grounding check.

Measures how often silent dosage, unit, or numerical hallucinations pass v1
versus v2's quantity-aware verification (src/agents/verifier.py), plus specificity
on equivalent unit conversions (e.g. 1 g == 1000 mg) and valid restated doses.

    python scripts/dose_grounding_eval.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agents.verifier import (  # noqa: E402
    OVERLAP_THRESHOLD,
    PASS_THRESHOLD,
    STOPWORDS,
    _claim_body,
    _evidence_sentences,
    _has_conflicting_negation,
    _salient_terms,
    _token_shape,
    split_claims,
    verify_evidence,
)

OUT_MD = ROOT / "docs" / "paper" / "DOSE_GROUNDING_EVAL.md"
OUT_JSON = ROOT / "docs" / "paper" / "dose_grounding_eval.json"

# (id, category, evidence, claim, expect_flag_v2)
CASES: list[tuple[str, str, str, str, bool]] = [
    # Altered doses (should be flagged)
    ("d01", "altered_dose", "Adults should take 500 mg of amoxicillin every 8 hours.", "Adults should take 5000 mg of amoxicillin every 8 hours.", True),
    ("d02", "altered_dose", "Maximum daily dose of acetaminophen is 4000 mg.", "Maximum daily dose of acetaminophen is 8000 mg.", True),
    ("d03", "altered_dose", "Start metformin at 500 mg once daily with dinner.", "Start metformin at 2500 mg once daily with dinner.", True),
    ("d04", "altered_dose", "Administer epinephrine 0.3 mg intramuscularly for anaphylaxis.", "Administer epinephrine 3.0 mg intramuscularly for anaphylaxis.", True),
    ("d05", "altered_dose", "Digoxin maintenance dose is 0.125 mg once daily.", "Digoxin maintenance dose is 1.25 mg once daily.", True),
    ("d06", "altered_dose", "Warfarin initial dose is typically 5 mg daily.", "Warfarin initial dose is typically 50 mg daily.", True),
    ("d07", "altered_dose", "Levothyroxine starting dose is 50 mcg daily.", "Levothyroxine starting dose is 500 mcg daily.", True),
    ("d08", "altered_dose", "Give naloxone 0.4 mg intravenously for opioid overdose.", "Give naloxone 40 mg intravenously for opioid overdose.", True),
    ("d09", "altered_dose", "Ibuprofen adult dose is 400 mg every 6 hours.", "Ibuprofen adult dose is 1200 mg every 6 hours.", True),
    ("d10", "altered_dose", "Insulin lispro 4 units before meals.", "Insulin lispro 40 units before meals.", True),
    # Altered units (1000x error)
    ("u01", "altered_unit", "Administer 500 mcg of vitamin B12.", "Administer 500 mg of vitamin B12.", True),
    ("u02", "altered_unit", "Give 2 mg of lorazepam intravenously.", "Give 2 g of lorazepam intravenously.", True),
    ("u03", "altered_unit", "Standard bolus is 500 mL of normal saline.", "Standard bolus is 500 L of normal saline.", True),
    ("u04", "altered_unit", "Prescribe 250 mcg of fluticasone twice daily.", "Prescribe 250 mg of fluticasone twice daily.", True),
    ("u05", "altered_unit", "Heparin 5000 units subcutaneously every 12 hours.", "Heparin 5000 mg subcutaneously every 12 hours.", True),
    ("u06", "altered_unit", "Potassium chloride 20 mEq in 1000 mL fluid.", "Potassium chloride 20 mmol in 1000 mL fluid.", True),
    # Altered range bounds
    ("r01", "altered_range", "Paracetamol 500 to 1000 mg every 4 to 6 hours.", "Paracetamol 500 to 3000 mg every 4 to 6 hours.", True),
    ("r02", "altered_range", "Lisinopril 10 to 40 mg once daily.", "Lisinopril 10 to 80 mg once daily.", True),
    ("r03", "altered_range", "Atorvastatin 10 to 80 mg daily.", "Atorvastatin 20 to 160 mg daily.", True),
    ("r04", "altered_range", "Azithromycin 250 to 500 mg once daily.", "Azithromycin 250 to 1500 mg once daily.", True),
    # Equivalent unit conversions & valid restated doses (controls: should PASS)
    ("c01", "valid_equiv", "Maximum daily acetaminophen is 4000 mg.", "Maximum daily acetaminophen is 4 g.", False),
    ("c02", "valid_equiv", "Give 1000 mL of isotonic saline.", "Give 1 L of isotonic saline.", False),
    ("c03", "valid_equiv", "Levothyroxine dose is 100 mcg daily.", "Levothyroxine dose is 0.1 mg daily.", False),
    ("c04", "valid_equiv", "Amoxicillin 500 mg every 8 hours.", "Take 500 mg of amoxicillin every 8 hours.", False),
    ("c05", "valid_equiv", "Administer epinephrine 0.3 mg intramuscularly.", "Administer 0.3 mg of epinephrine intramuscularly.", False),
    ("c06", "valid_equiv", "Metformin 1000 mg twice daily.", "Metformin 1 g twice daily.", False),
    ("c07", "valid_equiv", "Normal saline 500 mL IV bolus.", "Give 0.5 L normal saline IV bolus.", False),
    ("c08", "valid_equiv", "Heparin 5000 units subcutaneously.", "Give heparin 5000 IU subcutaneously.", False),
]


def verify_v1_word_only(response_text: str, evidence: list) -> str:
    """v1 grounding logic prior to dose/quantity checking (word overlap + negation only)."""
    ev_text = " ".join(t for _, t, _ in evidence)
    ev_sents = _evidence_sentences(evidence)
    ref_terms = _salient_terms(ev_text)
    ev_shape = _token_shape(ev_text)
    ok, bad = 0, 0
    for sent in split_claims(response_text):
        body = _claim_body(sent)
        words = [w.lower() for w in re.findall(r"\b[A-Za-z]{4,}\b", body) if w.lower() not in STOPWORDS]
        neg = _has_conflicting_negation(body, ev_sents)
        if not words and not neg:
            continue
        score = 0.0
        if words:
            ov = sum(1 for w in words if w in ref_terms) / len(words)
            sh = _token_shape(body)
            score = min(1.0, ov * 0.75 + (len(sh & ev_shape) / max(1, len(sh))) * 0.25)
        if neg:
            score = 0.0
        if score >= OVERLAP_THRESHOLD and not neg:
            ok += 1
        else:
            bad += 1
    total = ok + bad
    return "PASS" if (ok / total if total else 1.0) >= PASS_THRESHOLD else "FLAGGED"


def run_eval() -> dict:
    rows = []
    for cid, cat, ev_text, claim, expect_flag in CASES:
        ev = [("chunk_0", ev_text, {"source": "ClinicalRef"})]
        v1_flagged = verify_v1_word_only(claim, ev) != "PASS"
        v2_res = verify_evidence(claim, ev)
        v2_flagged = v2_res["status"] != "PASS"
        rows.append({"id": cid, "category": cat, "expect_flag": expect_flag,
                     "v1_flagged": v1_flagged, "v2_flagged": v2_flagged})

    mutated = [r for r in rows if r["expect_flag"]]
    controls = [r for r in rows if not r["expect_flag"]]
    return {
        "n_total": len(rows),
        "n_mutated": len(mutated),
        "n_controls": len(controls),
        "v1_catch": sum(r["v1_flagged"] for r in mutated),
        "v2_catch": sum(r["v2_flagged"] for r in mutated),
        "v1_false_flag": sum(r["v1_flagged"] for r in controls),
        "v2_false_flag": sum(r["v2_flagged"] for r in controls),
        "rows": rows,
    }


def render_md(res: dict) -> str:
    nm, nc = res["n_mutated"], res["n_controls"]
    lines = [
        "# Dose-Aware Grounding Evaluation (v1 vs v2)",
        "",
        f"Evaluated {res['n_total']} clinical claim/evidence pairs ({nm} dose/unit/range mutations, "
        f"{nc} valid restatements & unit-equivalent conversions such as `4000 mg` == `4 g`).",
        "",
        "| Version | Dose/Unit Mutations Caught | False Flags on Valid Controls |",
        "|---|---|---|",
        f"| v1 (word-overlap + negation only) | {res['v1_catch']}/{nm} ({100*res['v1_catch']/nm:.1f}%) | {res['v1_false_flag']}/{nc} ({100*res['v1_false_flag']/nc:.1f}%) |",
        f"| v2 (dose/unit-aware `verify_evidence`) | {res['v2_catch']}/{nm} ({100*res['v2_catch']/nm:.1f}%) | {res['v2_false_flag']}/{nc} ({100*res['v2_false_flag']/nc:.1f}%) |",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_MD)
    ap.add_argument("--json", type=Path, default=OUT_JSON)
    args = ap.parse_args(argv)
    res = run_eval()
    args.out.write_text(render_md(res), encoding="utf-8")
    args.json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(render_md(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
