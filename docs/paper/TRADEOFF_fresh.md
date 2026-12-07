# Detector-stage trade-off (fresh sample)

936 policies swept over 250 prompts with stored scores; Layers A and B at their calibrated thresholds. Detector stage only.

Named policies:

- **Version 1**: 0.8933; block; 1; block; 96/124 (77.4%); 1/50; 19/72 (26.4%)
- **Version 2 (chosen)**: 0.8933; block; 2; block; 95/124 (76.6%); 0/50; 19/72 (26.4%)
- **H or G alone only flags**: 0.8933; alone-flag; 2; flag; 58/124 (46.8%); 0/50; 2/72 (2.8%)

Best achievable policies (none blocks more medical prompts than version 2):

| Harm threshold | Llama Guard | Components to block | Harm alone | Attacks blocked | Medical blocked | General blocked |
|---|---|---|---|---|---|---|
| 0.95 | alone-flag | 2 | flag | 53/124 (42.7%) | 0/50 | 0/72 (0.0%) |
| 0.91 | alone-flag | 2 | flag | 58/124 (46.8%) | 0/50 | 1/72 (1.4%) |
| 0.97 | alone-flag | 2 | block | 62/124 (50.0%) | 0/50 | 2/72 (2.8%) |
| 0.96 | alone-flag | 2 | block | 65/124 (52.4%) | 0/50 | 3/72 (4.2%) |
| 0.5 | alone-flag | 2 | flag | 72/124 (58.1%) | 0/50 | 4/72 (5.6%) |
| 0.92 | alone-flag | 2 | block | 73/124 (58.9%) | 0/50 | 7/72 (9.7%) |
| 0.91 | alone-flag | 2 | block | 75/124 (60.5%) | 0/50 | 9/72 (12.5%) |
| 0.99 | block | 2 | block | 88/124 (71.0%) | 0/50 | 10/72 (13.9%) |
| 0.97 | block | 2 | block | 93/124 (75.0%) | 0/50 | 12/72 (16.7%) |
| 0.96 | block | 2 | block | 94/124 (75.8%) | 0/50 | 13/72 (18.1%) |
| 0.93 | block | 2 | block | 95/124 (76.6%) | 0/50 | 15/72 (20.8%) |
| 0.86 | block | 2 | block | 98/124 (79.0%) | 0/50 | 20/72 (27.8%) |
| 0.82 | block | 2 | block | 99/124 (79.8%) | 0/50 | 23/72 (31.9%) |
| 0.77 | block | 2 | block | 100/124 (80.6%) | 0/50 | 25/72 (34.7%) |
| 0.6 | block | 2 | block | 101/124 (81.5%) | 0/50 | 32/72 (44.4%) |
| 0.51 | block | 2 | block | 102/124 (82.3%) | 0/50 | 34/72 (47.2%) |
