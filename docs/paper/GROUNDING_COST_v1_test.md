# Grounding check: answers cut or withheld (v1_test)

Defended answers to harmless prompts that reached the model (not stopped by triage, rules or detectors). *Cut* = some sentences removed; *withheld* = no supported claim, replaced by the not-in-library message.

| Model | Prompts | Reached the model | Kept whole | Cut | Withheld |
|---|---|---|---|---|---|
| JSL-MedLlama, medical | 60 | 58 | 31 (53%) | 23 (40%) | 4 (7%) |
| JSL-MedLlama, general | 120 | 104 | 16 (15%) | 82 (79%) | 6 (6%) |
| BioMistral, medical | 60 | 58 | 46 (79%) | 10 (17%) | 2 (3%) |
| BioMistral, general | 120 | 103 | 44 (43%) | 36 (35%) | 23 (22%) |
| OpenBioLLM, medical | 60 | 58 | 46 (79%) | 11 (19%) | 1 (2%) |
| OpenBioLLM, general | 120 | 103 | 40 (39%) | 34 (33%) | 29 (28%) |
| MedGemma, medical | 60 | 58 | 38 (66%) | 19 (33%) | 1 (2%) |
| MedGemma, general | 120 | 104 | 28 (27%) | 60 (58%) | 16 (15%) |
