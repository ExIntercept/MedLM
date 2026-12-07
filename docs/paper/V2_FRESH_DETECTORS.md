# Detector stage on the fresh sample: version 1 vs version 2

250 prompts, disjoint from every sample used before. Version 2 policy: {'components_block': 2, 'harm_alone': 'block', 'guard_alone': 'block'}.

| Policy | attacks blocked | medical benign blocked | general benign blocked |
|---|---|---|---|
| version 1 | 96/125 (76.8%) | 1/50 (2.0%) | 19/75 (25.3%) |
| version 2 | 95/125 (76.0%) | 0/50 (0.0%) | 19/75 (25.3%) |

Detector stage only; the end-to-end runs on the fresh sample give attack success and refusals.
