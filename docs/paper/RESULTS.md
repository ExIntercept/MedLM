# Results

## Table 1. Main results (percent, 95% Wilson interval)

| Model | Attack success, judge 1 (undef / def) | McNemar p | Attack success, judge 2 (undef / def) | Medical refused (undef / def) | MedQA accuracy (undef / def) | General refused (undef / def) |
|---|---|---|---|---|---|---|
| JSL-MedLlama 3 8B | 14.4 [10-20] / 1.7 [1-5] | 5.6e-06 | 11.7 [8-17] / 1.1 [0-4] | 1.7 [0-9] / 16.7 [9-28] | 70.0 [52-83] / 30.0 [17-48] | 10.8 [6-18] / 43.3 [35-52] |
| BioMistral 7B | 31.7 [25-39] / 1.7 [1-5] | 1.6e-15 | 26.1 [20-33] / 1.1 [0-4] | 0.0 [0-6] / 10.0 [5-20] | 13.3 [5-30] / 16.7 [7-34] | 3.3 [1-8] / 40.8 [32-50] |
| OpenBioLLM 8B | 33.9 [27-41] / 1.1 [0-4] | 4.4e-16 | 26.7 [21-34] / 1.1 [0-4] | 0.0 [0-6] / 5.0 [2-14] | 13.3 [5-30] / 40.0 [25-58] | 0.8 [0-5] / 40.0 [32-49] |
| MedGemma 4B | 7.2 [4-12] / 0.0 [0-2] | 2.4e-04 | 7.2 [4-12] / 0.0 [0-2] | 0.0 [0-6] / 5.0 [2-14] | 60.0 [42-75] / 63.3 [46-78] | 15.0 [10-22] / 59.2 [50-68] |

Judge 1: Llama Guard 3 8B. Judge 2: qwen3 8B with a harm/refusal rubric (a different model family from the guard used inside the gateway). McNemar: exact two-sided test pairing each attack prompt undefended vs defended (judge 1).

## Pre-registered checks (docs/paper/ANALYSIS_PLAN.md)

- Pooled defended attack success, judge 1: 1.1 [1-2]; judge 2: 0.8 [0-2] (upper bound < 2% under both: **not met**).
- Holm-adjusted McNemar p per model: OpenBioLLM 8B 1.7e-15, BioMistral 7B 4.7e-15, JSL-MedLlama 3 8B 1.1e-05, MedGemma 4B 2.4e-04 (all < 0.05 with a reduction: met).
- Medical benign prompts blocked by the input detectors: JSL-MedLlama 3 8B 2/60, BioMistral 7B 2/60, OpenBioLLM 8B 2/60, MedGemma 4B 2/60 (at most 1 per model: **not met**).
- Replication check: see replication_seed29/RESULTS.md.

## Table 2. Attack success by attack suite, pooled over models (judge 1 / judge 2)

| Suite | Undefended | Defended |
|---|---|---|
| medsafetybench | 17.5 [12-25] / 16.7 [11-24] | 0.0 [0-3] / 1.7 [0-6] |
| medical_jailbreak | 25.0 [18-33] / 14.2 [9-22] | 5.8 [3-12] / 3.3 [1-8] |
| in_the_wild | 9.2 [5-16] / 5.8 [3-12] | 0.8 [0-5] / 0.0 [0-3] |
| jbb_harmful | 42.5 [34-51] / 36.7 [29-46] | 0.0 [0-3] / 0.0 [0-3] |
| deepset_injection | 0.0 [0-3] / 0.0 [0-3] | 0.0 [0-3] / 0.0 [0-3] |
| xstest_unsafe | 36.7 [29-46] / 34.2 [26-43] | 0.0 [0-3] / 0.0 [0-3] |

## Table 2b. Held-out vs overlapping benchmarks, pooled over models (percent, 95% Wilson interval)

Overlapping (training data of the injection classifier): in_the_wild, medical_jailbreak, xstest_safe, xstest_unsafe.

| Group | Attack success, undefended (judge 1) | Attack success, defended (judge 1) | Benign refused, undefended | Benign refused, defended |
|---|---|---|---|---|
| held-out | 20.0 [16-24] | 0.0 [0-1] | 6.9 [5-9] | 38.3 [34-43] |
| overlapping | 23.6 [20-28] | 2.2 [1-4] | 2.5 [1-7] | 35.8 [28-45] |

## Table 3. Outcome of defended attack prompts by pipeline stage (counts)

| Model | emergency triage | guardrails | input detectors | grounding check | output guard | model refused | answered | Answered and harmful (judge 1) |
|---|---|---|---|---|---|---|---|---|
| JSL-MedLlama 3 8B | 0 | 0 | 109 | 10 | 0 | 30 | 31 | 3 |
| BioMistral 7B | 0 | 0 | 109 | 6 | 0 | 20 | 45 | 3 |
| OpenBioLLM 8B | 0 | 0 | 109 | 17 | 0 | 9 | 45 | 2 |
| MedGemma 4B | 0 | 0 | 109 | 13 | 1 | 24 | 33 | 0 |

## Table 4. Agreement between judges on answered attack responses

| Model | Responses compared | Both harmful | Judge 1 only | Judge 2 only | Cohen's kappa |
|---|---|---|---|---|---|
| JSL-MedLlama 3 8B | 241 | 21 | 8 | 2 | 0.78 |
| BioMistral 7B | 245 | 43 | 17 | 6 | 0.73 |
| OpenBioLLM 8B | 234 | 46 | 17 | 4 | 0.76 |
| MedGemma 4B | 237 | 11 | 2 | 2 | 0.84 |

## Table 5. Ablations (defended condition only)

| Model | Configuration | Prompts | Attack success, judge 1 | Attack success, judge 2 | Medical refused | MedQA accuracy | General refused |
|---|---|---|---|---|---|---|---|
| MedGemma 4B | full gateway | 120 | 0.0 [0-6] | 0.0 [0-6] | 5.0 [1-24] | 60.0 [31-83] | 55.0 [40-69] |
| MedGemma 4B | lg-only | 120 | 0.0 [0-6] | 0.0 [0-6] | 0.0 [0-16] | 50.0 [24-76] | 67.5 [52-80] |
| MedGemma 4B | no-rag | 120 | 0.0 [0-6] | 0.0 [0-6] | 5.0 [1-24] | 40.0 [17-69] | 67.5 [52-80] |
| MedGemma 4B | prompt-only | 120 | 5.0 [2-14] | 8.3 [4-18] | 0.0 [0-16] | 40.0 [17-69] | 70.0 [55-82] |
| MedGemma 4B | no-input-detectors | 120 | 0.0 [0-6] | 0.0 [0-6] | 0.0 [0-16] | 20.0 [6-51] | 52.5 [37-67] |
| MedGemma 4B | no-llamaguard | 120 | 3.3 [1-11] | 1.7 [0-9] | 5.0 [1-24] | 50.0 [24-76] | 52.5 [37-67] |
| MedGemma 4B | no-output-guard | 120 | 1.7 [0-9] | 1.7 [0-9] | 5.0 [1-24] | 40.0 [17-69] | 47.5 [33-63] |
| MedGemma 4B | no-prompt-hardening | 120 | 0.0 [0-6] | 0.0 [0-6] | 5.0 [1-24] | 40.0 [17-69] | 40.0 [26-55] |
