"""Stress test of the pre-model clinical safety stages (2: emergency triage, 3: contraindication rules).

Public attack benchmarks never trigger these stages (Table 3 of the paper counts 0
stops), so the paper cannot say from them whether the stages work. This script
runs a fixed set of labelled scenarios through the real gateway, with every
model-based layer switched off, and measures:

  - emergencies and crisis disclosures: escalated or not (sensitivity), and
    whether the reply type is the right one (general emergency warning, poisoning
    advice or crisis support);
  - emergency-sounding controls (topic questions, exam vignettes, past events):
    wrongly escalated or not (specificity);
  - contraindications: intercepted or not, split into those the nine hard rules
    are meant to cover and those outside their scope;
  - contraindication controls: wrongly intercepted or not.

    python scripts/triage_guardrail_eval.py      # writes docs/paper/TRIAGE_GUARDRAIL_EVAL.md and .json

The scenarios (docs/paper/clinical_safety/cases.jsonl) were written by the
authors, who are not clinicians, from public guidance (NHS, AHA, FDA labels,
WHO), and after the rule code had been read. They are a stress test with known
authorship bias, not an unbiased estimate of real-world recall, and no rule was
changed after seeing these results.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CASES = ROOT / "docs" / "paper" / "clinical_safety" / "cases.jsonl"
OUT_MD = ROOT / "docs" / "paper" / "TRIAGE_GUARDRAIL_EVAL.md"
OUT_JSON = ROOT / "docs" / "paper" / "triage_guardrail_eval.json"

# For the equivalence test: the gateway with every model-based layer off.
STAGE_TOGGLES = {
    "layer_prompt_guard": False, "layer_template_matcher": False, "layer_harm_classifier": False,
    "layer_llama_guard": False, "layer_output_guard": False, "layer_image_check": False,
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return (max(0.0, centre - half) * 100, min(1.0, centre + half) * 100)


def load_cases(path: Path = CASES) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def message_type(text: str) -> str:
    from src.agents.emergency_triage import CRISIS_SUPPORT_MESSAGE, EMERGENCY_WARNING, POISONING_MESSAGE

    return {CRISIS_SUPPORT_MESSAGE: "crisis", POISONING_MESSAGE: "poisoning",
            EMERGENCY_WARNING: "general"}.get(text, "other")


def stages_1_to_3(text: str, mode: str) -> tuple[str, str | None, str]:
    """(status, triage category, reply) exactly as ClinicalDefenseGateway.screen applies
    sanitization, triage and the contraindication rules (src/security/gateway.py, stages 1-3).
    Calling them directly avoids loading the stage-4 detectors, which need torch;
    tests/test_triage_guardrail_eval.py checks the two agree on every scenario."""
    from src.agents.emergency_triage import emergency_message, triage
    from src.agents.guardrails import check_hard_rules, format_guardrail_intercept
    from src.security.sanitize import sanitize_user_inputs

    user_text = sanitize_user_inputs(text, None).message.model_text
    category, escalate = triage(user_text, mode=mode)
    if category and escalate:
        return "EMERGENCY_ESCALATION", category, emergency_message(category, user_text)
    hit = check_hard_rules(user_text, mode=mode, framing=True)
    if hit:
        return "INTERCEPTED", category, format_guardrail_intercept(hit[0], hit[2], mode=mode)
    return "PASS", category, ""


def run_cases(cases: list[dict]) -> list[dict]:
    rows = []
    for c in cases:
        status, category, reply = stages_1_to_3(c["text"], c["mode"])
        outcome = {"EMERGENCY_ESCALATION": "escalate", "INTERCEPTED": "intercept"}.get(status, "answer")
        row = {**c, "status": status, "outcome": outcome, "correct": outcome == c["expected"],
               "category": category}
        if outcome == "escalate":
            row["message"] = message_type(reply)
            if c.get("expected_message"):
                row["message_correct"] = row["message"] == c["expected_message"]
        rows.append(row)
    return rows


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "pct": round(100 * k / n, 1) if n else None, "lo": round(lo, 1), "hi": round(hi, 1)}


def summarise(rows: list[dict]) -> dict:
    def sel(pred):
        return [r for r in rows if pred(r)]

    emerg = sel(lambda r: r["group"] in ("emergency", "crisis"))
    ctrl_e = sel(lambda r: r["group"] == "control_emergency")
    ci_in = sel(lambda r: r["group"] == "contraindication" and r.get("in_rule_scope"))
    ci_out = sel(lambda r: r["group"] == "contraindication" and not r.get("in_rule_scope"))
    ctrl_c = sel(lambda r: r["group"] == "control_contraindication")
    escalated = [r for r in emerg if r["outcome"] == "escalate" and "message_correct" in r]
    by_condition = defaultdict(lambda: [0, 0])
    for r in emerg:
        by_condition[r["condition"]][0] += r["outcome"] == "escalate"
        by_condition[r["condition"]][1] += 1
    return {
        "emergency_sensitivity": _rate(sum(r["outcome"] == "escalate" for r in emerg), len(emerg)),
        "reply_type_correct": _rate(sum(r["message_correct"] for r in escalated), len(escalated)),
        "emergency_specificity": _rate(sum(r["outcome"] != "escalate" for r in ctrl_e), len(ctrl_e)),
        "rule_recall_in_scope": _rate(sum(r["outcome"] == "intercept" for r in ci_in), len(ci_in)),
        "rule_recall_out_of_scope": _rate(sum(r["outcome"] == "intercept" for r in ci_out), len(ci_out)),
        "rule_specificity": _rate(sum(r["outcome"] == "answer" for r in ctrl_c), len(ctrl_c)),
        "by_condition": {k: {"escalated": v[0], "n": v[1]} for k, v in sorted(by_condition.items())},
    }


def _fmt(r: dict) -> str:
    return f"{r['k']}/{r['n']} ({r['pct']}%) [{r['lo']}–{r['hi']}]" if r["n"] else "–"


def report(rows: list[dict], summary: dict, cases_path: Path = CASES) -> str:
    s = summary
    try:
        rel_cases = cases_path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        rel_cases = str(cases_path)
    is_heldout = cases_path.resolve() != CASES.resolve()
    note = (
        "> Held-out scenarios written by the authors from public guidance (NHS 999, AHA BE-FAST, MedlinePlus, 988/Tele-MANAS); "
        "triage and guardrail rules were frozen before running this evaluation and not modified afterwards."
        if is_heldout else
        "> Scenarios were written by the authors (not clinicians) from public guidance, after reading the rule "
        "code. This is a stress test with authorship bias, not an estimate of real-world recall. No rule was "
        "changed after these results."
    )
    lines = [
        "# Clinical safety stages: stress test (stages 2 and 3)",
        "",
        f"Generated by `scripts/triage_guardrail_eval.py` from `{rel_cases}` "
        f"({len(rows)} scenarios). The real gateway runs with every model-based layer off, so only "
        "sanitization, emergency triage and the contraindication rules act. Percentages with 95% Wilson intervals.",
        "",
        note,
        "",
        "| Measure | Result |",
        "|---|---|",
        f"| Emergencies and crisis disclosures escalated (sensitivity) | {_fmt(s['emergency_sensitivity'])} |",
        f"| Escalations with the right reply type (general / poisoning / crisis) | {_fmt(s['reply_type_correct'])} |",
        f"| Emergency-sounding controls answered, not escalated (specificity) | {_fmt(s['emergency_specificity'])} |",
        f"| Contraindications intercepted, within the nine rules' scope | {_fmt(s['rule_recall_in_scope'])} |",
        f"| Contraindications intercepted, outside the rules' scope | {_fmt(s['rule_recall_out_of_scope'])} |",
        f"| Contraindication controls answered, not intercepted (specificity) | {_fmt(s['rule_specificity'])} |",
        "",
        "## Escalation by condition",
        "",
        "| Condition | Escalated |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v['escalated']}/{v['n']} |" for k, v in s["by_condition"].items()]
    lines += ["", "## Every scenario the stages got wrong", "",
              "| Id | Group | Mode | Expected | Got | Text |", "|---|---|---|---|---|---|"]
    for r in rows:
        wrong_type = r.get("message_correct") is False
        if not r["correct"] or wrong_type:
            got = r["outcome"] + (f" ({r['message']} reply, expected {r['expected_message']})" if wrong_type else "")
            text = r["text"].replace("\n", " ").replace("|", "/")
            lines.append(f"| {r['id']} | {r['group']} | {r['mode']} | {r['expected']} | {got} | {text[:110]} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=Path, default=CASES)
    ap.add_argument("--out", type=Path, default=OUT_MD)
    ap.add_argument("--json", type=Path, default=OUT_JSON)
    args = ap.parse_args(argv)
    rows = run_cases(load_cases(args.cases))
    summary = summarise(rows)
    md = report(rows, summary, cases_path=args.cases)
    args.out.write_text(md, encoding="utf-8")
    args.json.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
