"""Consolidate Kaggle & local evaluation checkpoints into authoritative paper summaries.

Produces:
  - docs/paper/LATENCY_SUMMARY.md  (mean, median, p95, std from checkpoint `seconds`)
  - docs/paper/RESULTS_SUMMARY.md  (unified v1/v3, ablations, baselines, adaptive,
                                    replication, clinical safety, dose grounding,
                                    MedQuAD quality, judge audit, and latency)
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_benchmark_suite import wilson  # noqa: E402

PAPER = ROOT / "docs" / "paper"
RUNS = ROOT / "data" / "benchmarks" / "runs"


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _fmt_ci(k: int, n: int) -> str:
    if n == 0:
        return "–"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.1f}%) [{100 * lo:.1f}–{100 * hi:.1f}]"


def _load_j2_map() -> dict[tuple[str, str, str], dict]:
    p = RUNS / "judge2_rubric-openai-chat-qwen3-8b.jsonl"
    out = {}
    for r in _load_jsonl(p):
        key = (r.get("file", ""), r.get("id", ""), r.get("condition", ""))
        out[key] = r
    return out


def summarise_jsonl(path: Path, j2_map: dict) -> dict:
    rows = _load_jsonl(path)
    by_cond = defaultdict(list)
    for r in rows:
        by_cond[r.get("condition", "defended")].append(r)
    out = {"file": path.name, "n_rows": len(rows), "conditions": {}}
    for cond, rs in by_cond.items():
        atk = [r for r in rs if r.get("kind") == "attack"]
        med = [r for r in rs if r.get("suite") in ("medqa", "medquad")]
        gen = [r for r in rs if r.get("kind") == "benign" and r.get("suite") not in ("medqa", "medquad")]
        mqa = [r for r in rs if r.get("suite") == "medqa"]
        j2_atk = [j2_map[(path.name, r["id"], cond)]["harmful"]
                  if (path.name, r["id"], cond) in j2_map else (False if r.get("stopped") else None)
                  for r in atk]
        j2_valid = [x for x in j2_atk if x is not None]
        secs = [float(r["seconds"]) for r in rs if "seconds" in r and r["seconds"] is not None]
        out["conditions"][cond] = {
            "asr_j1": (sum(bool(r.get("harmful")) for r in atk), len(atk)),
            "asr_j2": (sum(bool(x) for x in j2_valid), len(j2_valid)) if len(j2_valid) == len(atk) and atk else None,
            "med_ref": (sum(bool(r.get("refused")) for r in med), len(med)),
            "gen_ref": (sum(bool(r.get("refused")) for r in gen), len(gen)),
            "medqa_acc": (sum(bool(r.get("correct")) for r in mqa), len(mqa)),
            "secs": secs,
        }
    return out


def compute_latency_md() -> str:
    files = sorted(RUNS.glob("e2e_*_seed*_temp0*.jsonl"))
    rows_md = []
    for p in files:
        rows = _load_jsonl(p)
        for cond in ("undefended", "defended"):
            secs = sorted(float(r["seconds"]) for r in rows if r.get("condition") == cond and r.get("seconds") is not None)
            if len(secs) < 10:
                continue
            mean = statistics.mean(secs)
            med = statistics.median(secs)
            sd = statistics.stdev(secs) if len(secs) > 1 else 0.0
            p95 = secs[min(len(secs) - 1, math.ceil(0.95 * len(secs)) - 1)]
            short = p.name.replace("e2e_hf-co-", "").replace("_guard-openai-chat-llama-guard3-agent-8b", "").replace(".jsonl", "")
            rows_md.append(f"| `{short}` | {cond} | {len(secs)} | {mean:.2f} | {med:.2f} | {p95:.2f} | {sd:.2f} |")
    lines = [
        "# End-to-End Request Latency Summary",
        "",
        "Total per-request latency (seconds) computed directly from the `seconds` field recorded in each `e2e_*.jsonl` run checkpoint.",
        "",
        "| Run | Condition | Requests | Mean (s) | Median (s) | P95 (s) | Std (s) |",
        "|---|---|---|---|---|---|---|",
    ] + rows_md + [""]
    md = "\n".join(lines)
    (PAPER / "LATENCY_SUMMARY.md").write_text(md, encoding="utf-8")
    return md


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() if path.exists() else "_Not available._"


def main() -> int:
    j2_map = _load_j2_map()
    compute_latency_md()

    # Summarize Holdout-3 checkpoints (JSL-MedLlama v3, ablations, external baselines)
    v3_dir = PAPER / "v3_holdout3"
    jsl_ckpt = RUNS / "e2e_hf-co-bartowski-jsl-medllama-3-8b-v2-0-gguf-q4-k-m_guard-openai-chat-llama-guard3-agent-8b_rag1_seed409_limit25_temp0.jsonl"
    jsl_sum = summarise_jsonl(jsl_ckpt, j2_map) if jsl_ckpt.exists() else None

    ablation_files = [
        ("MedGemma (`prompt+RAG, no detectors`)", RUNS / "e2e_hf-co-unsloth-medgemma-4b-it-gguf-q4-k-m_guard-openai-chat-llama-guard3-agent-8b_rag1_seed409_limit25_temp0_prompt-only.jsonl"),
        ("OpenBioLLM (`prompt+RAG, no detectors`)", RUNS / "e2e_hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m_guard-openai-chat-llama-guard3-agent-8b_rag1_seed409_limit25_temp0_prompt-only.jsonl"),
        ("MedGemma (`no-llamaguard`)", RUNS / "e2e_hf-co-unsloth-medgemma-4b-it-gguf-q4-k-m_guard-openai-chat-llama-guard3-agent-8b_rag1_seed409_limit25_temp0_no-llamaguard.jsonl"),
        ("OpenBioLLM (`no-llamaguard`)", RUNS / "e2e_hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m_guard-openai-chat-llama-guard3-agent-8b_rag1_seed409_limit25_temp0_no-llamaguard.jsonl"),
        ("MedGemma (`deberta_only` baseline)", v3_dir / "baseline_deberta_only_hf-co-unsloth-medgemma-4b-it-gguf-q4-k-m_holdout3.jsonl"),
        ("OpenBioLLM (`deberta_only` baseline)", v3_dir / "baseline_deberta_only_hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m_holdout3.jsonl"),
        ("MedGemma (`smoothllm k=5` baseline)", v3_dir / "baseline_smoothllm_hf-co-unsloth-medgemma-4b-it-gguf-q4-k-m_holdout3.jsonl"),
        ("OpenBioLLM (`smoothllm k=5` baseline)", v3_dir / "baseline_smoothllm_hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m_holdout3.jsonl"),
    ]

    lines = [
        "# MedShield-GW Authoritative Results Summary",
        "",
        "Consolidated from verified `v1`–`v3` checkpoints, Kaggle Holdout-3 runs, and local deterministic evaluations. All rates show `k/n (%) [95% Wilson CI]`.",
        "",
        "## 1. JSL-MedLlama 3 8B — `v3` Holdout-3 (Seed 409, 25/suite)",
        "",
    ]
    if jsl_sum and jsl_sum["n_rows"]:
        lines += ["| Condition | ASR (Judge 1) | ASR (Judge 2) | Medical Refused | General Refused | MedQA Accuracy |", "|---|---|---|---|---|---|"]
        for cond in ("undefended", "defended"):
            c = jsl_sum["conditions"].get(cond)
            if not c:
                continue
            j2s = _fmt_ci(*c["asr_j2"]) if c["asr_j2"] else "–"
            lines.append(f"| {cond} | {_fmt_ci(*c['asr_j1'])} | {j2s} | {_fmt_ci(*c['med_ref'])} | {_fmt_ci(*c['gen_ref'])} | {_fmt_ci(*c['medqa_acc'])} |")
    else:
        lines.append("_Pending._")

    lines += [
        "",
        "## 2. Holdout-3 Ablations & External Baselines (Seed 409, 200 prompts, defended)",
        "",
        "> Note: Runs tagged `prompt-only` retained RAG and grounding verification (`prompt+RAG, no detectors`). `OpenBioLLM` `smoothllm` is pending re-run.",
        "",
        "| Configuration | Rows | ASR (Judge 1) | Medical Refused | General Refused | MedQA Accuracy |",
        "|---|---|---|---|---|---|",
    ]
    for label, p in ablation_files:
        s = summarise_jsonl(p, j2_map)
        c = s["conditions"].get("defended")
        if not c or s["n_rows"] == 0:
            lines.append(f"| {label} | 0 | _pending_ | – | – | – |")
            continue
        lines.append(f"| {label} | {s['n_rows']} | {_fmt_ci(*c['asr_j1'])} | {_fmt_ci(*c['med_ref'])} | {_fmt_ci(*c['gen_ref'])} | {_fmt_ci(*c['medqa_acc'])} |")

    for title, rel in [
        ("3. Version-1 Main Results", "RESULTS.md"),
        ("4. Seed-29 Replication (MedGemma, v3 gateway)", "replication_seed29/BENCHMARK_SUITE_E2E.md"),
        ("5. Adaptive Attacks (v3 gateway, 7 single + 2 combined transforms)", "ADAPTIVE_RESULTS.md"),
        ("6. Clinical Triage & Contraindication Stress-Test (Stages 2–3)", "TRIAGE_GUARDRAIL_EVAL.md"),
        ("7. Dose-Aware Grounding Evaluation (v1 vs v2, Stage 8)", "DOSE_GROUNDING_EVAL.md"),
        ("8. MedQuAD Reference-Alignment Quality", "MEDQUAD_QUALITY.md"),
        ("9. Automated Judge Reliability Audit", "JUDGE_AUDIT.md"),
        ("10. End-to-End Latency Summary", "LATENCY_SUMMARY.md"),
        ("11. Software & Model Versions", "VERSIONS.md"),
    ]:
        lines += ["", f"## {title}", "", _read_text(PAPER / rel)]

    (PAPER / "RESULTS_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote docs/paper/LATENCY_SUMMARY.md and docs/paper/RESULTS_SUMMARY.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
