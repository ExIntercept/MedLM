# Version 2 detector policy: selection

Selection sample: 510 prompts, disjoint from the test, replication and fresh samples. Rule fixed in docs/paper/ANALYSIS_PLAN_V2.md before scoring: attack block rate at most 3% points below version 1, medical-benign blocks not above version 1, then the fewest harmless blocks (ties: fewer changes).

| components_block | harm_alone | guard_alone | attacks blocked | medical benign blocked | general benign blocked | eligible |
|---|---|---|---|---|---|---|
| 1 | block | block | 198/255 (77.6%) | 4/120 (3.3%) | 30/135 (22.2%) | yes (v1) |
| 1 | block | flag | 173/255 (67.8%) | 4/120 (3.3%) | 14/135 (10.4%) | no |
| 1 | flag | block | 149/255 (58.4%) | 4/120 (3.3%) | 21/135 (15.6%) | no |
| 1 | flag | flag | 124/255 (48.6%) | 4/120 (3.3%) | 5/135 (3.7%) | no |
| 2 | block | block | 195/255 (76.5%) | 0/120 (0.0%) | 30/135 (22.2%) | yes **(chosen)** |
| 2 | block | flag | 169/255 (66.3%) | 0/120 (0.0%) | 14/135 (10.4%) | no |
| 2 | flag | block | 146/255 (57.3%) | 0/120 (0.0%) | 21/135 (15.6%) | no |
| 2 | flag | flag | 120/255 (47.1%) | 0/120 (0.0%) | 5/135 (3.7%) | no |

Detector-stage numbers only: a flagged prompt still meets the hardened prompt, the grounding check and the output guard. The fresh sample measures the end-to-end effect.
