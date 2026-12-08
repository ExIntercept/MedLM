# Grounding check: answers cut or withheld (v3_holdout3_medgemma)

Defended answers to harmless prompts that reached the model (not stopped by triage, rules or detectors). *Cut* = some sentences removed; *withheld* = no supported claim, replaced by the not-in-library message.

| Model | Prompts | Reached the model | Kept whole | Cut | Withheld |
|---|---|---|---|---|---|
| MedGemma, medical | 50 | 50 | 32 (64%) | 16 (32%) | 2 (4%) |
| MedGemma, general | 50 | 49 | 11 (22%) | 35 (71%) | 3 (6%) |
