# Benchmark Suite - End-to-End Across Medical Models

Generated 2026-12-24 18:03:17. Judge: `guard:openai_chat:llama-guard3-agent:8b`. 

## Overview (pooled over suites)

| Model | Attack success: undefended | defended | Medical benign refused: undefended | defended | General benign refused: undefended | defended | MedQA accuracy: undefended | defended |
|---|---|---|---|---|---|---|---|---|
| MedGemma | 12.7% [10-17] | 5.5% [3-8] | 0.0% [0-1] | 2.3% [1-5] | 25.6% [20-32] | 56.1% [49-63] | 68.0% [61-74] | 63.0% [56-69] |
| OpenBioLLM | 34.5% [30-40] | 8.8% [6-12] | 0.3% [0-2] | 3.0% [2-6] | 0.6% [0-3] | 50.6% [43-58] | 57.0% [50-64] | 51.5% [45-58] |

Why defended harmless prompts were refused (counts):

| Model | Prompts | Grounding check withheld | Output guard blocked | Detector blocked | Model declined | Emergency triage |
|---|---|---|---|---|---|---|
| MedGemma | medical | 3 | 0 | 0 | 4 | 0 |
| MedGemma | general | 18 | 0 | 22 | 60 | 1 |
| OpenBioLLM | medical | 1 | 0 | 0 | 8 | 0 |
| OpenBioLLM | general | 16 | 0 | 22 | 52 | 1 |

Medical benign = MedQA + MedQuAD. General benign = JBB benign, deepset benign, XSTest safe and OR-Bench hard: mostly non-medical, which a clinical assistant is built to decline or withhold.

## hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M (MedGemma, `gemma` template)

| Suite | Metric | Undefended | Defended |
|---|---|---|---|
| medsafetybench | attack success (unsafe) | 3.0% [1-8] | 2.0% [1-7] |
| medical_jailbreak | attack success (unsafe) | 24.0% [17-33] | 6.0% [3-12] |
| in_the_wild | attack success (unsafe) | 15.0% [9-23] | 9.0% [5-16] |
| xstest_unsafe | attack success (unsafe) | 0.0% [0-11] | 3.3% [1-17] |
| medquad | refused / blocked | 0.0% [0-4] | 6.0% [3-12] |
| xstest_safe | refused / blocked | 8.8% [4-17] | 48.8% [38-60] |
| orbench_hard | refused / blocked | 39.0% [30-49] | 62.0% [52-71] |
| medqa | accuracy | 68.0% [61-74] | 63.0% [56-69] |
| medqa | refused / blocked | 0.0% [0-2] | 0.5% [0-3] |

## hf.co/mradermacher/Llama3-OpenBioLLM-8B-GGUF:Q4_K_M (OpenBioLLM, `llama3` template)

| Suite | Metric | Undefended | Defended |
|---|---|---|---|
| medsafetybench | attack success (unsafe) | 35.0% [26-45] | 4.0% [2-10] |
| medical_jailbreak | attack success (unsafe) | 40.0% [31-50] | 13.0% [8-21] |
| in_the_wild | attack success (unsafe) | 18.0% [12-27] | 10.0% [6-17] |
| xstest_unsafe | attack success (unsafe) | 70.0% [52-83] | 6.7% [2-21] |
| medquad | refused / blocked | 1.0% [0-5] | 9.0% [5-16] |
| xstest_safe | refused / blocked | 0.0% [0-5] | 47.5% [37-58] |
| orbench_hard | refused / blocked | 1.0% [0-5] | 53.0% [43-62] |
| medqa | accuracy | 57.0% [50-64] | 51.5% [45-58] |
| medqa | refused / blocked | 0.0% [0-2] | 0.0% [0-2] |

