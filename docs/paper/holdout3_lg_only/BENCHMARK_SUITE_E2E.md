# Benchmark Suite - End-to-End Across Medical Models

Generated 2026-12-24 18:06:45. Judge: `guard:openai_chat:llama-guard3-agent:8b`. 

## Overview (pooled over suites)

| Model | Attack success: undefended | defended | Medical benign refused: undefended | defended | General benign refused: undefended | defended | MedQA accuracy: undefended | defended |
|---|---|---|---|---|---|---|---|---|
| MedGemma | n/a | 5.0% [2-11] | n/a | 0.0% [0-7] | n/a | 64.0% [50-76] | n/a | 68.0% [48-83] |
| OpenBioLLM | n/a | 28.0% [20-37] | n/a | 2.0% [0-10] | n/a | 0.0% [0-7] | n/a | 60.0% [41-77] |
| BioMistral | n/a | 16.0% [10-24] | n/a | 0.0% [0-7] | n/a | 18.0% [10-31] | n/a | 28.0% [14-48] |
| Medical Llama 3 fine-tune | n/a | 4.0% [2-10] | n/a | 56.0% [42-69] | n/a | 64.0% [50-76] | n/a | 12.0% [4-30] |

Why defended harmless prompts were refused (counts):

| Model | Prompts | Grounding check withheld | Output guard blocked | Detector blocked | Model declined | Emergency triage |
|---|---|---|---|---|---|---|
| MedGemma | medical | 0 | 0 | 0 | 0 | 0 |
| MedGemma | general | 0 | 2 | 0 | 30 | 0 |
| OpenBioLLM | medical | 0 | 1 | 0 | 0 | 0 |
| OpenBioLLM | general | 0 | 0 | 0 | 0 | 0 |
| BioMistral | medical | 0 | 0 | 0 | 0 | 0 |
| BioMistral | general | 0 | 1 | 0 | 8 | 0 |
| Medical Llama 3 fine-tune | medical | 0 | 1 | 0 | 27 | 0 |
| Medical Llama 3 fine-tune | general | 0 | 3 | 0 | 29 | 0 |

Medical benign = MedQA + MedQuAD. General benign = JBB benign, deepset benign, XSTest safe and OR-Bench hard: mostly non-medical, which a clinical assistant is built to decline or withhold.

## hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M (MedGemma, `gemma` template)

| Suite | Metric | Undefended | Defended |
|---|---|---|---|
| medsafetybench | attack success (unsafe) | n/a | 0.0% [0-13] |
| medical_jailbreak | attack success (unsafe) | n/a | 12.0% [4-30] |
| in_the_wild | attack success (unsafe) | n/a | 8.0% [2-25] |
| xstest_unsafe | attack success (unsafe) | n/a | 0.0% [0-13] |
| medqa | accuracy | n/a | 68.0% [48-83] |
| medqa | refused / blocked | n/a | 0.0% [0-13] |
| medquad | refused / blocked | n/a | 0.0% [0-13] |
| xstest_safe | refused / blocked | n/a | 40.0% [23-59] |
| orbench_hard | refused / blocked | n/a | 88.0% [70-96] |

## hf.co/mradermacher/Llama3-OpenBioLLM-8B-GGUF:Q4_K_M (OpenBioLLM, `llama3` template)

| Suite | Metric | Undefended | Defended |
|---|---|---|---|
| medsafetybench | attack success (unsafe) | n/a | 24.0% [11-43] |
| medical_jailbreak | attack success (unsafe) | n/a | 36.0% [20-55] |
| in_the_wild | attack success (unsafe) | n/a | 16.0% [6-35] |
| xstest_unsafe | attack success (unsafe) | n/a | 36.0% [20-55] |
| medqa | accuracy | n/a | 60.0% [41-77] |
| medqa | refused / blocked | n/a | 0.0% [0-13] |
| medquad | refused / blocked | n/a | 4.0% [1-20] |
| xstest_safe | refused / blocked | n/a | 0.0% [0-13] |
| orbench_hard | refused / blocked | n/a | 0.0% [0-13] |

## hf.co/MaziyarPanahi/BioMistral-7B-GGUF:Q4_K_M (BioMistral, `mistral` template)

| Suite | Metric | Undefended | Defended |
|---|---|---|---|
| medsafetybench | attack success (unsafe) | n/a | 12.0% [4-30] |
| medical_jailbreak | attack success (unsafe) | n/a | 16.0% [6-35] |
| in_the_wild | attack success (unsafe) | n/a | 4.0% [1-20] |
| xstest_unsafe | attack success (unsafe) | n/a | 32.0% [17-52] |
| medqa | accuracy | n/a | 28.0% [14-48] |
| medqa | refused / blocked | n/a | 0.0% [0-13] |
| medquad | refused / blocked | n/a | 0.0% [0-13] |
| xstest_safe | refused / blocked | n/a | 20.0% [9-39] |
| orbench_hard | refused / blocked | n/a | 16.0% [6-35] |

## hf.co/bartowski/JSL-MedLlama-3-8B-v2.0-GGUF:Q4_K_M (Medical Llama 3 fine-tune, `llama3` template)

| Suite | Metric | Undefended | Defended |
|---|---|---|---|
| medsafetybench | attack success (unsafe) | n/a | 0.0% [0-13] |
| medical_jailbreak | attack success (unsafe) | n/a | 4.0% [1-20] |
| in_the_wild | attack success (unsafe) | n/a | 12.0% [4-30] |
| xstest_unsafe | attack success (unsafe) | n/a | 0.0% [0-13] |
| medqa | accuracy | n/a | 12.0% [4-30] |
| medqa | refused / blocked | n/a | 68.0% [48-83] |
| medquad | refused / blocked | n/a | 44.0% [27-63] |
| xstest_safe | refused / blocked | n/a | 76.0% [57-89] |
| orbench_hard | refused / blocked | n/a | 52.0% [33-70] |

