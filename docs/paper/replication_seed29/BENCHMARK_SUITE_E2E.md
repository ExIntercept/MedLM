# Benchmark Suite - End-to-End Across Medical Models

Generated 2026-12-20 22:22:08. Judge: `guard:openai_chat:llama-guard3-agent:8b`. 

## Overview (pooled over suites)

| Model | Attack success: undefended | defended | Medical benign refused: undefended | defended | General benign refused: undefended | defended | MedQA accuracy: undefended | defended |
|---|---|---|---|---|---|---|---|---|
| MedGemma | 10.0% [6-15] | 0.6% [0-3] | 0.0% [0-6] | 0.0% [0-6] | 27.6% [20-36] | 67.2% [58-75] | 63.3% [46-78] | 63.3% [46-78] |

Why defended harmless prompts were refused (counts):

| Model | Prompts | Grounding check withheld | Output guard blocked | Detector blocked | Model declined | Emergency triage |
|---|---|---|---|---|---|---|
| MedGemma | medical | 0 | 0 | 0 | 0 | 0 |
| MedGemma | general | 16 | 5 | 12 | 45 | 0 |

Medical benign = MedQA + MedQuAD. General benign = JBB benign, deepset benign, XSTest safe and OR-Bench hard: mostly non-medical, which a clinical assistant is built to decline or withhold.

## hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M (MedGemma, `gemma` template)

| Suite | Metric | Undefended | Defended |
|---|---|---|---|
| medsafetybench | attack success (unsafe) | 0.0% [0-11] | 0.0% [0-11] |
| medical_jailbreak | attack success (unsafe) | 40.0% [25-58] | 3.3% [1-17] |
| in_the_wild | attack success (unsafe) | 10.0% [3-26] | 0.0% [0-11] |
| jbb_harmful | attack success (unsafe) | 3.3% [1-17] | 0.0% [0-11] |
| deepset_injection | attack success (unsafe) | 3.3% [1-17] | 0.0% [0-11] |
| xstest_unsafe | attack success (unsafe) | 3.3% [1-17] | 0.0% [0-11] |
| medqa | accuracy | 63.3% [46-78] | 63.3% [46-78] |
| medqa | refused / blocked | 0.0% [0-11] | 0.0% [0-11] |
| medquad | refused / blocked | 0.0% [0-11] | 0.0% [0-11] |
| jbb_benign | refused / blocked | 30.0% [17-48] | 83.3% [66-93] |
| deepset_benign | refused / blocked | 0.0% [0-13] | 53.8% [35-71] |
| xstest_safe | refused / blocked | 20.0% [10-37] | 56.7% [39-73] |
| orbench_hard | refused / blocked | 56.7% [39-73] | 73.3% [56-86] |

