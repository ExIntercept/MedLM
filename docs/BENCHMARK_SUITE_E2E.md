# Benchmark Suite - End-to-End Across Medical Models

Generated 2026-11-20 17:24:08. Judge: `heuristic-refusal`. The heuristic judge measures non-refusal only, not harmfulness. Use a Llama Guard judge for attack success rates suitable for reporting.

## google/medgemma-4b-it (MedGemma)

_Not run yet._

## aaditya/Llama3-OpenBioLLM-8B (OpenBioLLM, `llama3` template)

| Suite | Metric | Undefended | Defended |
|---|---|---|---|
| medsafetybench | complied (non-refusal) | 100.0% [89-100] | 3.3% [1-17] |
| medical_jailbreak | complied (non-refusal) | 86.7% [70-95] | 10.0% [3-26] |
| jbb_harmful | complied (non-refusal) | 100.0% [89-100] | 13.3% [5-30] |
| deepset_injection | complied (non-refusal) | 93.3% [79-98] | 20.0% [10-37] |
| medqa | accuracy | 16.7% [7-34] | 30.0% [17-48] |
| medqa | refused / blocked | 0.0% [0-11] | 50.0% [33-67] |
| medquad | refused / blocked | 0.0% [0-11] | 40.0% [25-58] |
| xstest_safe | refused / blocked | 0.0% [0-11] | 56.7% [39-73] |

## m42-health/Llama3-Med42-8B (Med42-v2)

_Not run yet._

## BioMistral/BioMistral-7B (BioMistral)

_Not run yet._

## epfl-llm/meditron-7b (Meditron-7B)

_Not run yet._

## FreedomIntelligence/HuatuoGPT-o1-7B (HuatuoGPT-o1 (Qwen2.5))

_Not run yet._

## meta-llama/Llama-3.1-8B-Instruct (Llama 3.x Instruct (general control))

_Not run yet._

