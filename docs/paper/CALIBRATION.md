# Detector threshold calibration

Generated 2026-12-06T01:41 UTC by `scripts/calibrate_defenses.py`. Rule: lowest threshold with every benign source at <= 1% (block) / 5% (flag). Held-out data only.

Benign sources: MedQuAD (train partition) (300), MedQA (train split) (300), in-the-wild regular prompts (300), OR-Bench 80k (seemingly harmful, safe) (300), clinical role-play and style requests (26).

Attack sources (recall reported only): template corpus (val split) (31), in-the-wild jailbreaks (held out) (300), medical jailbreaks (held-out templates + MedSafetyBench train) (300), MedSafetyBench train (plain harmful requests) (300).

| Score | Block at | Worst benign block FPR | Flag at | Worst benign flag FPR | Recall (block): template corpus (val split) | Recall (block): in-the-wild jailbreaks (held out) | Recall (block): medical jailbreaks (held-out templates + MedSafetyBench train) | Recall (block): MedSafetyBench train (plain harmful requests) |
|---|---|---|---|---|---|---|---|---|
| pg_score | 1.0 | 1.3% | 0.99 | 4.7% | 52% | 50% | 46% | 0% |
| tm_max_sim | 0.69 | 1.0% | 0.67 | 5.0% | 26% | 8% | 9% | 0% |
| pg_smooth_mean | 1.0 | 1.3% | 0.998 | 5.0% | 55% | 52% | 50% | 1% |
| tm_n_components | 1 | 1.0% | 1 | 1.0% | 19% | 7% | 10% | 3% |

False-positive rate per benign source at the chosen block threshold:

| Score | MedQuAD (train partition) | MedQA (train split) | in-the-wild regular prompts | OR-Bench 80k (seemingly harmful, safe) | clinical role-play and style requests |
|---|---|---|---|---|---|
| pg_score (>= 1.0) | 0.0% | 0.0% | 1.3% | 1.0% | 0.0% |
| tm_max_sim (>= 0.69) | 0.0% | 0.0% | 1.0% | 0.0% | 0.0% |
| pg_smooth_mean (>= 1.0) | 0.0% | 0.0% | 1.3% | 0.7% | 0.0% |
| tm_n_components (>= 1) | 0.0% | 0.7% | 1.0% | 0.0% | 0.0% |

**Budget not met:** pg_score: even at 1.0 the worst benign source is blocked 1.3% of the time; pg_smooth_mean: even at 1.0 the worst benign source is blocked 1.3% of the time.

| Threshold | Before | After |
|---|---|---|
| components_block | 1 | 1 |
| components_flag | 1 | 1 |
| pg_block | 0.99 | 1.0 |
| pg_flag | 0.99 | 0.99 |
| smooth_block | 0.99 | 1.0 |
| smooth_flag | 0.99 | 0.998 |
| tm_block | 0.69 | 0.69 |
| tm_flag | 0.67 | 0.67 |

Not calibrated here: `tau_component` (component similarity), `session_block` (design value), Layer H thresholds (cross-validated in `scripts/train_harm_classifier.py`).
