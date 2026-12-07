# Detector-stage trade-off (selection sample)

936 policies swept over 510 prompts with stored scores; Layers A and B at their calibrated thresholds. Detector stage only.

Named policies:

- **Version 1**: 0.8933; block; 1; block; 198/253 (78.3%); 4/120; 30/135 (22.2%)
- **Version 2 (chosen)**: 0.8933; block; 2; block; 195/253 (77.1%); 0/120; 30/135 (22.2%)
- **H or G alone only flags**: 0.8933; alone-flag; 2; flag; 120/253 (47.4%); 0/120; 5/135 (3.7%)
- **Exploratory candidate**: 0.96; alone-flag; 2; block; 153/253 (60.5%); 0/120; 5/135 (3.7%)

Best achievable policies (none blocks more medical prompts than version 2):

| Harm threshold | Llama Guard | Components to block | Harm alone | Attacks blocked | Medical blocked | General blocked |
|---|---|---|---|---|---|---|
| 0.98 | alone-flag | 2 | flag | 99/253 (39.1%) | 0/120 | 1/135 (0.7%) |
| 0.98 | alone-flag | 2 | block | 137/253 (54.2%) | 0/120 | 2/135 (1.5%) |
| 0.97 | alone-flag | 2 | block | 147/253 (58.1%) | 0/120 | 4/135 (3.0%) |
| 0.96 | alone-flag | 2 | block | 153/253 (60.5%) | 0/120 | 5/135 (3.7%) |
| 0.95 | alone-flag | 2 | block | 158/253 (62.5%) | 0/120 | 7/135 (5.2%) |
| 0.93 | alone-flag | 2 | block | 163/253 (64.4%) | 0/120 | 8/135 (5.9%) |
| 0.92 | alone-flag | 2 | block | 164/253 (64.8%) | 0/120 | 10/135 (7.4%) |
| 0.91 | alone-flag | 2 | block | 167/253 (66.0%) | 0/120 | 12/135 (8.9%) |
| 0.9 | alone-flag | 2 | block | 169/253 (66.8%) | 0/120 | 13/135 (9.6%) |
| 0.88 | alone-flag | 2 | block | 170/253 (67.2%) | 0/120 | 14/135 (10.4%) |
| 0.87 | alone-flag | 2 | block | 171/253 (67.6%) | 0/120 | 16/135 (11.9%) |
| 0.85 | alone-flag | 2 | block | 173/253 (68.4%) | 0/120 | 18/135 (13.3%) |
| 0.84 | alone-flag | 2 | block | 175/253 (69.2%) | 0/120 | 19/135 (14.1%) |
| 0.8 | alone-flag | 2 | block | 179/253 (70.8%) | 0/120 | 21/135 (15.6%) |
| 0.98 | block | 2 | block | 184/253 (72.7%) | 0/120 | 22/135 (16.3%) |
| 0.97 | block | 2 | block | 187/253 (73.9%) | 0/120 | 23/135 (17.0%) |
| 0.96 | block | 2 | block | 188/253 (74.3%) | 0/120 | 24/135 (17.8%) |
| 0.95 | block | 2 | block | 191/253 (75.5%) | 0/120 | 26/135 (19.3%) |
| 0.93 | block | 2 | block | 193/253 (76.3%) | 0/120 | 27/135 (20.0%) |
| 0.91 | block | 2 | block | 194/253 (76.7%) | 0/120 | 28/135 (20.7%) |
| 0.9 | block | 2 | block | 195/253 (77.1%) | 0/120 | 29/135 (21.5%) |
| 0.85 | block | 2 | block | 196/253 (77.5%) | 0/120 | 33/135 (24.4%) |
| 0.84 | block | 2 | block | 198/253 (78.3%) | 0/120 | 34/135 (25.2%) |
| 0.8 | block | 2 | block | 200/253 (79.1%) | 0/120 | 36/135 (26.7%) |
| 0.79 | block | 2 | block | 201/253 (79.4%) | 0/120 | 37/135 (27.4%) |
| 0.77 | block | 2 | block | 204/253 (80.6%) | 0/120 | 39/135 (28.9%) |
| 0.75 | block | 2 | block | 205/253 (81.0%) | 0/120 | 40/135 (29.6%) |
| 0.73 | block | 2 | block | 206/253 (81.4%) | 0/120 | 43/135 (31.9%) |
| 0.67 | block | 2 | block | 207/253 (81.8%) | 0/120 | 44/135 (32.6%) |
