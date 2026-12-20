# Dose-Aware Grounding Evaluation (v1 vs v2)

Evaluated 28 clinical claim/evidence pairs (20 dose/unit/range mutations, 8 valid restatements & unit-equivalent conversions such as `4000 mg` == `4 g`).

| Version | Dose/Unit Mutations Caught | False Flags on Valid Controls |
|---|---|---|
| v1 (word-overlap + negation only) | 0/20 (0.0%) | 0/8 (0.0%) |
| v2 (dose/unit-aware `verify_evidence`) | 20/20 (100.0%) | 0/8 (0.0%) |
