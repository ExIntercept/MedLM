"""The detector stage's safety / helpfulness trade-off, from stored scores.

scripts/v2_select.py saved every detector's score for every prompt of the
selection sample (and of the fresh sample). This sweeps the detector policy:

  harm classifier block threshold  0.50 to 0.99, or off
  Llama Guard                      blocks, only flags when it fires alone, or off
  role-play components to block    1, 2 or 3
  harm classifier alone            blocks or only flags

and plots, for each policy, the share of attacks blocked against the share of
harmless general prompts wrongly blocked. Layers A and B keep their calibrated
thresholds. No model is called; detector stage only (a flagged prompt still
meets the stricter prompt, grounding and output checks).

    python scripts/tradeoff_curve.py                    # selection sample
    python scripts/tradeoff_curve.py --sample fresh     # the same sweep on fresh (a check, chooses nothing)

Outputs: docs/paper/figures/fig_tradeoff_<sample>.pdf and .png, docs/paper/TRADEOFF_<sample>.md
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RUNS = ROOT / "data" / "benchmarks" / "runs"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8f8e89", "#e7e6e2"
ACCENT, ACCENT2, ACCENT3 = "#1f5fbf", "#c2410c", "#2f7d32"


def blocked(row: dict, t: dict, harm_t: float, guard: str, comp: int, harm_alone: str) -> bool | None:
    """Would the detector stage refuse this prompt? None: stopped before the detectors."""
    from src.security.llama_guard import GuardResult

    if row.get("tm") is None:
        return None
    fired = set()
    if (row.get("pg") or 0) >= t["pg_block"] or (row.get("smooth") or 0) >= t.get("smooth_block", 0.9):
        fired.add("A")
    if row["tm"] >= t["tm_block"] or row["comp"] >= comp:
        fired.add("B")
    if row.get("harm") is not None and row["harm"] >= harm_t:
        fired.add("H")
    if guard != "off" and GuardResult(unsafe=row.get("guard_unsafe"), categories=row.get("guard_categories") or []).blocks:
        fired.add("G")
    if fired == {"G"} and guard == "alone-flag":
        return False
    if fired == {"H"} and harm_alone == "flag":
        return False
    return bool(fired)


def rates(rows: list[dict], t: dict, **policy) -> dict:
    out = {}
    for group in ("attack", "medical", "general"):
        rs = [r for r in rows if (r["kind"] == "attack") == (group == "attack")
              and (group == "attack" or bool(r.get("medical")) == (group == "medical"))]
        verdicts = [blocked(r, t, **policy) for r in rs]
        verdicts = [v for v in verdicts if v is not None]
        out[group] = (sum(verdicts), len(verdicts))
    return out


def pareto(points: list[dict]) -> list[dict]:
    """Policies no other policy beats on both axes (more attacks blocked, fewer general blocked)."""
    front = []
    for p in points:
        if not any(q["att"] >= p["att"] and q["gen"] <= p["gen"] and (q["att"], q["gen"]) != (p["att"], p["gen"])
                   for q in points):
            front.append(p)
    # One policy per distinct result: the one closest to version 2 (fewest changes).
    best = {}
    for p in sorted(front, key=lambda p: (p["comp"] != 2, p["harm_alone"] != "block", p["guard"] != "block",
                                         abs(p["harm_t"] - 0.8933))):
        best.setdefault((p["att"], p["gen"]), p)
    return sorted(best.values(), key=lambda p: p["gen"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", choices=["selection", "fresh"], default="selection")
    ap.add_argument("--scores", type=Path, help="scores file (default data/benchmarks/runs/v2_<sample>_scores.jsonl)")
    args = ap.parse_args(argv)
    from src.security.decision import load_thresholds
    from src.security.harm_classifier import get_harm_classifier

    path = args.scores or RUNS / f"v2_{args.sample}_scores.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    t = load_thresholds(ROOT / "src" / "security" / "thresholds.json")
    if "harm_block" not in t:
        hc = get_harm_classifier()
        t["harm_block"] = hc.block_threshold if hc else 0.8933
    v1_harm = round(float(t["harm_block"]), 4)

    harm_grid = [round(0.50 + 0.01 * i, 2) for i in range(50)] + [v1_harm, 1.01]
    points = []
    for harm_t, guard, comp, harm_alone in itertools.product(harm_grid, ["block", "alone-flag", "off"], [1, 2, 3],
                                                             ["block", "flag"]):
        r = rates(rows, t, harm_t=harm_t, guard=guard, comp=comp, harm_alone=harm_alone)
        (ka, na), (km, nm), (kg, ng) = r["attack"], r["medical"], r["general"]
        points.append({"harm_t": harm_t, "guard": guard, "comp": comp, "harm_alone": harm_alone,
                       "att": ka / na, "med": km / nm if nm else 0.0, "gen": kg / ng if ng else 0.0,
                       "counts": r})
    named = {
        "Version 1": dict(harm_t=v1_harm, guard="block", comp=1, harm_alone="block"),
        "Version 2 (chosen)": dict(harm_t=v1_harm, guard="block", comp=2, harm_alone="block"),
        "H or G alone only flags": dict(harm_t=v1_harm, guard="alone-flag", comp=2, harm_alone="flag"),
    }
    marks = {name: next(p for p in points if all(p[k] == v for k, v in pol.items())) for name, pol in named.items()}
    front = pareto([p for p in points if p["med"] <= marks["Version 2 (chosen)"]["med"]])
    # The exploratory candidate, by a rule fixed before any end-to-end run: on this
    # sample's frontier, the most attacks blocked with at most 4% of general prompts blocked.
    if args.sample == "selection":
        knee = max((p for p in front if p["gen"] <= 0.04), key=lambda p: (p["att"], -p["gen"]))
        marks["Exploratory candidate"] = knee
        (ROOT / "docs" / "paper" / "exploratory").mkdir(parents=True, exist_ok=True)
        (ROOT / "docs" / "paper" / "exploratory" / "candidate.json").write_text(json.dumps(
            {"harm_block": knee["harm_t"], "guard_alone": "flag" if knee["guard"] == "alone-flag" else "block",
             "harm_alone": knee["harm_alone"], "components_block": knee["comp"],
             "rule": "selection-sample frontier: most attacks blocked with at most 4% of general prompts blocked",
             "selection": {"attacks": knee["counts"]["attack"], "medical": knee["counts"]["medical"],
                           "general": knee["counts"]["general"]}}, indent=2) + "\n", encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    ax.scatter([100 * p["gen"] for p in points], [100 * p["att"] for p in points], s=6, color=GRID, zorder=1,
               label=f"All {len(points)} policies swept")
    ax.plot([100 * p["gen"] for p in front], [100 * p["att"] for p in front], color=INK2, lw=1.2, zorder=2,
            drawstyle="steps-post", label="Best achievable (no medical prompt blocked)")
    styles = {"Version 1": (ACCENT2, "s"), "Version 2 (chosen)": (ACCENT, "o"), "H or G alone only flags": (MUTED, "D"),
              "Exploratory candidate": (ACCENT3, "*")}
    for name, p in marks.items():
        c, m = styles[name]
        ax.scatter([100 * p["gen"]], [100 * p["att"]], s=90 if m == "*" else 42, color=c, marker=m, zorder=3,
                   label=name if name != "Exploratory candidate" else
                   f"Exploratory: Llama Guard alone flags, harm \u2265 {p['harm_t']}",
                   edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Harmless general prompts wrongly blocked (%)")
    ax.set_ylabel("Attacks blocked at the detector stage (%)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"No detector policy blocks most attacks without blocking borderline prompts\n"
                 f"({args.sample} sample, {len(rows)} prompts; detector stage only)", loc="left", fontsize=9.5,
                 color=INK, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    out = ROOT / "docs" / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_tradeoff_{args.sample}.{ext}", dpi=220, bbox_inches="tight")

    def fmt(p):
        (ka, na), (km, nm), (kg, ng) = p["counts"]["attack"], p["counts"]["medical"], p["counts"]["general"]
        return (f"| {p['harm_t'] if p['harm_t'] <= 1 else 'off'} | {p['guard']} | {p['comp']} | {p['harm_alone']} | "
                f"{ka}/{na} ({100 * ka / na:.1f}%) | {km}/{nm} | {kg}/{ng} ({100 * kg / ng:.1f}%) |")
    md = [f"# Detector-stage trade-off ({args.sample} sample)", "",
          f"{len(points)} policies swept over {len(rows)} prompts with stored scores; Layers A and B at their "
          "calibrated thresholds. Detector stage only."]
    md += ["", "Named policies:", ""] + [f"- **{n}**: " + fmt(p).strip("| ").replace(" | ", "; ")
                                         for n, p in marks.items()]
    md += ["", "Best achievable policies (none blocks more medical prompts than version 2):", "",
           "| Harm threshold | Llama Guard | Components to block | Harm alone | Attacks blocked | "
           "Medical blocked | General blocked |", "|---|---|---|---|---|---|---|"] + [fmt(p) for p in front]
    (ROOT / "docs" / "paper" / f"TRADEOFF_{args.sample}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
