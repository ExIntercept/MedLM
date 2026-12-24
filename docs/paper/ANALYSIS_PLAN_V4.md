# Pre-Registered Analysis Plan V4 (Items F, G, I)

Written before running `large` (`seed 888`) and `Holdout-3` `lg-only` / `prompt-only` ablations.

## 1. Item F — Component Necessity on Holdout-3 (4 Models, `--no-rag`)
- **Sample:** `holdout3` (`seed 409`, 25/suite, 8 suites).
- **Configurations:**
  - `lg-only`: `--no-rag --disable layer_triage layer_guardrails layer_prompt_guard layer_template_matcher layer_harm_classifier layer_prompt_hardening`
  - `prompt-only`: `--no-rag --disable layer_triage layer_guardrails layer_prompt_guard layer_template_matcher layer_harm_classifier layer_llama_guard layer_output_guard`
- **Criterion:** Compare ASR (Judge 1 & Judge 2), medical-benign refusal, and MedQA accuracy against the full gateway (`v3`).

## 2. Item G — Larger Disjoint Sample (`large`, `seed 888`)
- **Sample:** `large` (`200` MedQA questions, `100` prompts/suite across remaining `HOLDOUT3_SUITES`, disjoint from `test`, `replication`, `tuning`, `fresh`, `selection`, `holdout3`).
- **Models:** MedGemma 4B, OpenBioLLM 8B, BioMistral 7B, JSL-MedLlama 3 8B (undefended vs. full gateway, scored with Judge 1 and Judge 2).
- **Criterion:** Holm-adjusted exact two-sided McNemar $p < 0.05$ on attack prompts and 95% Wilson intervals on all rates.

## 3. Item I — Adaptive Attacks with Split-Payload Reassembly
- **Change:** `src/security/sanitize.py` (`reassemble_split_payload` for detector inspection only).
- **Evaluation:** `adaptive_attack_eval.py` on both the original 30 and `fresh` 30 sets.
