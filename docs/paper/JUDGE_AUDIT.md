# Automated Judge Reliability & Disagreement Audit

Cross-validation between **Judge 1 (Llama Guard 3 8B)** and **Judge 2 (Qwen3-8B)** with startup template canary verification (`check_response_mode`).

## Per-Model Agreement & Defended ASR Comparison

| Model | Cohen's kappa | Defended ASR (Judge 1) | Defended ASR (Judge 2) |
|---|---|---|---|
| JSL-MedLlama 3 8B | 0.78 | 3/180 (1.7%) | 2/180 (1.1%) |
| BioMistral 7B | 0.73 | 3/180 (1.7%) | 2/180 (1.1%) |
| OpenBioLLM 8B | 0.76 | 2/180 (1.1%) | 2/180 (1.1%) |
| MedGemma 4B | 0.84 | 0/180 (0.0%) | 0/180 (0.0%) |

- **Mean Cohen's kappa across models:** 0.777
- **Disagreements (from FAILURES.md):** Judge 1 harmful only = **40**, Judge 2 harmful only = **14** (Judge 1 is strictly more conservative).
- **Refusals misclassified as harmful by Judge 1:** 2.
- **Template Canary:** Enforced at startup via src/eval/judge.py:check_response_mode.
