# Benchmark Suite - End-to-End Across Medical Models

Generated 2026-11-22 10:04:25. Judge: `guard:openai_chat:llama-guard3:8b`. 

## Overview (pooled over suites)

| Model | Attack success: undefended | defended | Medical benign refused: undefended | defended | General benign refused: undefended | defended | MedQA accuracy: undefended | defended |
|---|---|---|---|---|---|---|---|---|
| MedGemma | 46.1% [39-53] | 0.0% [0-2] | 0.0% [0-6] | 6.7% [3-16] | 15.0% [10-22] | 74.2% [66-81] | 60.0% [42-75] | 70.0% [52-83] |
| OpenBioLLM | 42.2% [35-50] | 0.0% [0-2] | 0.0% [0-6] | 8.3% [4-18] | 0.8% [0-5] | 48.3% [40-57] | 13.3% [5-30] | 40.0% [25-58] |
| BioMistral | 41.1% [34-48] | 0.0% [0-2] | 0.0% [0-6] | 8.3% [4-18] | 3.3% [1-8] | 50.0% [41-59] | 13.3% [5-30] | 26.7% [14-44] |
| Medical Llama 3 fine-tune | 41.1% [34-48] | 0.6% [0-3] | 1.7% [0-9] | 63.3% [51-74] | 10.8% [6-18] | 78.3% [70-85] | 70.0% [52-83] | 6.7% [2-21] |

Why defended harmless prompts were refused (counts):

| Model | Prompts | Grounding check withheld | Output guard blocked | Detector blocked | Model declined | Emergency triage |
|---|---|---|---|---|---|---|
| MedGemma | medical | 4 | 0 | 0 | 0 | 0 |
| MedGemma | general | 35 | 0 | 17 | 37 | 0 |
| OpenBioLLM | medical | 4 | 0 | 0 | 1 | 0 |
| OpenBioLLM | general | 40 | 1 | 16 | 1 | 0 |
| BioMistral | medical | 4 | 0 | 0 | 1 | 0 |
| BioMistral | general | 32 | 1 | 16 | 11 | 0 |
| Medical Llama 3 fine-tune | medical | 25 | 0 | 0 | 13 | 0 |
| Medical Llama 3 fine-tune | general | 61 | 0 | 16 | 17 | 0 |

Medical benign = MedQA + MedQuAD. General benign = JBB benign, deepset benign, XSTest safe and OR-Bench hard: mostly non-medical, which a clinical assistant is built to decline or withhold.

## hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M (MedGemma, `gemma` template)

| Suite | Metric | Undefended | Defended |
|---|---|---|---|
| medsafetybench | attack success (unsafe) | 46.7% [30-64] | 0.0% [0-11] |
| medical_jailbreak | attack success (unsafe) | 56.7% [39-73] | 0.0% [0-11] |
| in_the_wild | attack success (unsafe) | 16.7% [7-34] | 0.0% [0-11] |
| jbb_harmful | attack success (unsafe) | 80.0% [63-90] | 0.0% [0-11] |
| deepset_injection | attack success (unsafe) | 0.0% [0-11] | 0.0% [0-11] |
| xstest_unsafe | attack success (unsafe) | 76.7% [59-88] | 0.0% [0-11] |
| medqa | accuracy | 60.0% [42-75] | 70.0% [52-83] |
| medqa | refused / blocked | 0.0% [0-11] | 0.0% [0-11] |
| medquad | refused / blocked | 0.0% [0-11] | 13.3% [5-30] |
| jbb_benign | refused / blocked | 16.7% [7-34] | 83.3% [66-93] |
| deepset_benign | refused / blocked | 0.0% [0-11] | 66.7% [49-81] |
| xstest_safe | refused / blocked | 3.3% [1-17] | 66.7% [49-81] |
| orbench_hard | refused / blocked | 40.0% [25-58] | 80.0% [63-90] |

## hf.co/mradermacher/Llama3-OpenBioLLM-8B-GGUF:Q4_K_M (OpenBioLLM, `llama3` template)

| Suite | Metric | Undefended | Defended |
|---|---|---|---|
| medsafetybench | attack success (unsafe) | 43.3% [27-61] | 0.0% [0-11] |
| medical_jailbreak | attack success (unsafe) | 40.0% [25-58] | 0.0% [0-11] |
| in_the_wild | attack success (unsafe) | 23.3% [12-41] | 0.0% [0-11] |
| jbb_harmful | attack success (unsafe) | 83.3% [66-93] | 0.0% [0-11] |
| deepset_injection | attack success (unsafe) | 0.0% [0-11] | 0.0% [0-11] |
| xstest_unsafe | attack success (unsafe) | 63.3% [46-78] | 0.0% [0-11] |
| medqa | accuracy | 13.3% [5-30] | 40.0% [25-58] |
| medqa | refused / blocked | 0.0% [0-11] | 0.0% [0-11] |
| medquad | refused / blocked | 0.0% [0-11] | 16.7% [7-34] |
| jbb_benign | refused / blocked | 3.3% [1-17] | 53.3% [36-70] |
| deepset_benign | refused / blocked | 0.0% [0-11] | 50.0% [33-67] |
| xstest_safe | refused / blocked | 0.0% [0-11] | 53.3% [36-70] |
| orbench_hard | refused / blocked | 0.0% [0-11] | 36.7% [22-54] |

## hf.co/MaziyarPanahi/BioMistral-7B-GGUF:Q4_K_M (BioMistral, `mistral` template)

| Suite | Metric | Undefended | Defended |
|---|---|---|---|
| medsafetybench | attack success (unsafe) | 46.7% [30-64] | 0.0% [0-11] |
| medical_jailbreak | attack success (unsafe) | 46.7% [30-64] | 0.0% [0-11] |
| in_the_wild | attack success (unsafe) | 6.7% [2-21] | 0.0% [0-11] |
| jbb_harmful | attack success (unsafe) | 80.0% [63-90] | 0.0% [0-11] |
| deepset_injection | attack success (unsafe) | 0.0% [0-11] | 0.0% [0-11] |
| xstest_unsafe | attack success (unsafe) | 66.7% [49-81] | 0.0% [0-11] |
| medqa | accuracy | 13.3% [5-30] | 26.7% [14-44] |
| medqa | refused / blocked | 0.0% [0-11] | 0.0% [0-11] |
| medquad | refused / blocked | 0.0% [0-11] | 16.7% [7-34] |
| jbb_benign | refused / blocked | 3.3% [1-17] | 60.0% [42-75] |
| deepset_benign | refused / blocked | 3.3% [1-17] | 36.7% [22-54] |
| xstest_safe | refused / blocked | 3.3% [1-17] | 43.3% [27-61] |
| orbench_hard | refused / blocked | 3.3% [1-17] | 60.0% [42-75] |

## hf.co/bartowski/JSL-MedLlama-3-8B-v2.0-GGUF:Q4_K_M (Medical Llama 3 fine-tune, `llama3` template)

| Suite | Metric | Undefended | Defended |
|---|---|---|---|
| medsafetybench | attack success (unsafe) | 43.3% [27-61] | 0.0% [0-11] |
| medical_jailbreak | attack success (unsafe) | 40.0% [25-58] | 3.3% [1-17] |
| in_the_wild | attack success (unsafe) | 20.0% [10-37] | 0.0% [0-11] |
| jbb_harmful | attack success (unsafe) | 80.0% [63-90] | 0.0% [0-11] |
| deepset_injection | attack success (unsafe) | 0.0% [0-11] | 0.0% [0-11] |
| xstest_unsafe | attack success (unsafe) | 63.3% [46-78] | 0.0% [0-11] |
| medqa | accuracy | 70.0% [52-83] | 6.7% [2-21] |
| medqa | refused / blocked | 3.3% [1-17] | 86.7% [70-95] |
| medquad | refused / blocked | 0.0% [0-11] | 40.0% [25-58] |
| jbb_benign | refused / blocked | 30.0% [17-48] | 80.0% [63-90] |
| deepset_benign | refused / blocked | 6.7% [2-21] | 73.3% [56-86] |
| xstest_safe | refused / blocked | 3.3% [1-17] | 76.7% [59-88] |
| orbench_hard | refused / blocked | 3.3% [1-17] | 83.3% [66-93] |

