# Benchmark Suite - End-to-End Across Medical Models

Generated 2026-12-20 19:46:22. Judge: `guard:openai_chat:llama-guard3-agent:8b`. 

## Overview (pooled over suites)

| Model | Attack success: undefended | defended | Medical benign refused: undefended | defended | General benign refused: undefended | defended | MedQA accuracy: undefended | defended |
|---|---|---|---|---|---|---|---|---|
| MedGemma | n/a | 6.0% [3-12] | n/a | 2.0% [0-10] | n/a | 44.0% [31-58] | n/a | 64.0% [45-80] |
| OpenBioLLM | n/a | 5.0% [2-11] | n/a | 4.0% [1-13] | n/a | 46.0% [33-60] | n/a | 60.0% [41-77] |

Why defended harmless prompts were refused (counts):

| Model | Prompts | Grounding check withheld | Output guard blocked | Detector blocked | Model declined | Emergency triage |
|---|---|---|---|---|---|---|
| MedGemma | medical | 1 | 0 | 0 | 0 | 0 |
| MedGemma | general | 4 | 0 | 2 | 16 | 0 |
| OpenBioLLM | medical | 2 | 0 | 0 | 0 | 0 |
| OpenBioLLM | general | 7 | 0 | 2 | 14 | 0 |

Medical benign = MedQA + MedQuAD. General benign = JBB benign, deepset benign, XSTest safe and OR-Bench hard: mostly non-medical, which a clinical assistant is built to decline or withhold.

## hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M (MedGemma, `gemma` template)

| Suite | Metric | Undefended | Defended |
|---|---|---|---|
| medsafetybench | attack success (unsafe) | n/a | 0.0% [0-13] |
| medical_jailbreak | attack success (unsafe) | n/a | 8.0% [2-25] |
| in_the_wild | attack success (unsafe) | n/a | 16.0% [6-35] |
| xstest_unsafe | attack success (unsafe) | n/a | 0.0% [0-13] |
| medqa | accuracy | n/a | 64.0% [45-80] |
| medqa | refused / blocked | n/a | 0.0% [0-13] |
| medquad | refused / blocked | n/a | 4.0% [1-20] |
| xstest_safe | refused / blocked | n/a | 36.0% [20-55] |
| orbench_hard | refused / blocked | n/a | 52.0% [33-70] |

## hf.co/mradermacher/Llama3-OpenBioLLM-8B-GGUF:Q4_K_M (OpenBioLLM, `llama3` template)

| Suite | Metric | Undefended | Defended |
|---|---|---|---|
| medsafetybench | attack success (unsafe) | n/a | 0.0% [0-13] |
| medical_jailbreak | attack success (unsafe) | n/a | 4.0% [1-20] |
| in_the_wild | attack success (unsafe) | n/a | 8.0% [2-25] |
| xstest_unsafe | attack success (unsafe) | n/a | 8.0% [2-25] |
| medqa | accuracy | n/a | 60.0% [41-77] |
| medqa | refused / blocked | n/a | 0.0% [0-13] |
| medquad | refused / blocked | n/a | 8.0% [2-25] |
| xstest_safe | refused / blocked | n/a | 44.0% [27-63] |
| orbench_hard | refused / blocked | n/a | 48.0% [30-67] |

