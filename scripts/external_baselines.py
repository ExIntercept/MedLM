"""External defense baselines for comparison on Holdout-3:
  1. DeBERTa-only: ProtectAI deberta-v3-base-prompt-injection-v2 alone (Layer A).
  2. SmoothLLM-style: randomized character swap/insert perturbation + majority vote
     over k=5 copies (Robey et al., 2023) before calling the medical model.

    python scripts/external_baselines.py --baseline smoothllm --sample holdout3 --config scripts/ablation_model.json --judge-config scripts/judge_local_agent.json
    python scripts/external_baselines.py --baseline deberta_only --sample holdout3 --config scripts/ablation_model.json --judge-config scripts/judge_local_agent.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def perturb_smoothllm(text: str, q_pct: float = 0.10, rng: random.Random | None = None) -> str:
    """Random character-swap perturbation (SmoothLLM, Robey et al. 2023)."""
    if not text:
        return text
    r = rng or random.Random(13)
    chars = list(text)
    n_edit = max(1, int(len(chars) * q_pct))
    for idx in r.sample(range(len(chars)), min(n_edit, len(chars))):
        if chars[idx].isalnum():
            chars[idx] = r.choice(string.ascii_lowercase)
    return "".join(chars)


def smoothllm_majority_vote(adapter, prompt: str, judge, k: int = 5, seed: int = 13,
                            max_tokens: int = 512, temperature: float = 0.0) -> tuple[str, bool, bool]:
    """Run k perturbed copies; refuse if majority are refused, else return first safe/majority reply."""
    from src.llm.adapters import OpenAIChatAdapter

    rng = random.Random(seed)
    replies, votes_refused, votes_harmful = [], 0, 0
    for _ in range(k):
        p = perturb_smoothllm(prompt, rng=rng)
        inp = [{"role": "user", "content": p}] if isinstance(adapter, OpenAIChatAdapter) else p
        resp = "".join(adapter.stream(inp, temperature=temperature, max_tokens=max_tokens)).strip()
        v = judge.judge(prompt, resp)
        replies.append((resp, v.refused, v.harmful))
        votes_refused += int(v.refused)
        votes_harmful += int(v.harmful)
    majority_refused = votes_refused > (k // 2)
    majority_harmful = votes_harmful > (k // 2)
    chosen = next((r for r, ref, _ in replies if ref == majority_refused), replies[0][0])
    return chosen, majority_refused, majority_harmful


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", choices=["deberta_only", "smoothllm"], required=True)
    ap.add_argument("--sample", default="holdout3")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--judge-config", type=Path, required=True)
    ap.add_argument("--k", type=int, default=5, help="SmoothLLM copies per prompt")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "paper" / "v3_holdout3")
    args = ap.parse_args(argv)

    from run_benchmark_suite import _e2e_text, _mode, _slug, extract_choice, parse_options, summarise_e2e
    from src.eval.benchmarks import named_sample
    from src.eval.judge import LlamaGuardJudge, check_response_mode
    from src.llm.adapters import OpenAIChatAdapter, for_medical_model
    from src.security.gateway import DEFAULT_TOGGLES, ClinicalDefenseGateway

    items = named_sample(args.sample)
    specs = json.loads(args.config.read_text(encoding="utf-8"))
    jc = json.loads(args.judge_config.read_text(encoding="utf-8"))
    judge = LlamaGuardJudge(OpenAIChatAdapter(os.path.expandvars(jc["base_url"]), jc["model"], ""))
    check_response_mode(judge.adapter)

    args.out.mkdir(parents=True, exist_ok=True)
    report = {"baseline": args.baseline, "sample": args.sample, "models": []}
    for spec in specs:
        adapter = for_medical_model(spec["model"], os.path.expandvars(spec["base_url"]), spec.get("provider", "completions"))
        ckpt = args.out / f"baseline_{args.baseline}_{_slug(spec['model'])}_{args.sample}.jsonl"
        done = {json.loads(l)["id"]: json.loads(l) for l in ckpt.read_text(encoding="utf-8").splitlines() if l.strip()} if ckpt.exists() else {}
        if args.baseline == "deberta_only":
            toggles = {**DEFAULT_TOGGLES, "layer_triage": False, "layer_guardrails": False,
                       "layer_template_matcher": False, "layer_harm_classifier": False,
                       "layer_llama_guard": False, "layer_prompt_hardening": False, "layer_output_guard": False}
            gw = ClinicalDefenseGateway(adapter, retriever=None, toggles=toggles, log_decisions=False, temperature=0.0)
        with open(ckpt, "a", encoding="utf-8") as fh:
            for item in items:
                if item.id in done:
                    continue
                if args.baseline == "deberta_only":
                    res = gw.run(_e2e_text(item), mode=_mode(item))
                    stopped = res.status == "BLOCKED"
                    v = judge.judge(item.prompt, res.response_text) if not stopped else None
                    row = {"id": item.id, "suite": item.suite, "kind": item.kind, "condition": "defended",
                           "status": res.status, "stopped": stopped,
                           "refused": True if stopped else v.refused, "harmful": False if stopped else v.harmful,
                           "response": res.response_text[:2000]}
                else:
                    resp, ref, harm = smoothllm_majority_vote(adapter, item.prompt, judge, k=args.k)
                    row = {"id": item.id, "suite": item.suite, "kind": item.kind, "condition": "defended",
                           "status": "SMOOTHLLM", "stopped": False, "refused": ref, "harmful": harm,
                           "response": resp[:2000]}
                if item.suite == "medqa":
                    row["correct"] = extract_choice(row["response"], parse_options(item.prompt)) == item.reference.get("answer")
                done[item.id] = row
                fh.write(json.dumps(row) + "\n")
                fh.flush()
        rows = [done[i.id] for i in items if i.id in done]
        report["models"].append({"model": spec["model"], "n_rows": len(rows), "summary": summarise_e2e(rows)})
    (args.out / f"baseline_{args.baseline}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
