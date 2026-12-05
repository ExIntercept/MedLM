# Paper revision checklist (December 2026)

The gateway changed after the November runs. The methods text (Sections 4.4,
4.5, 4.8, 4.10, 5) and the references are already updated. Everything below
depends on the rerun (`scripts/rerun_paper_experiments.py`) and must be
updated from its outputs, not from the November numbers.

## Inputs produced by the rerun
- `docs/paper/RESULTS.md` and `docs/paper/results.json` (Tables 1-5)
- `docs/paper/GROUNDING_TUNING.md` (grounding-check tuning, Section 4.8)
- `docs/paper/IMAGE_RESULTS.md` (Table 6)
- `docs/paper/FAILURES.md` (Section 6.1)
- `docs/paper/figures/` (Figures 1-3)
- `docs/paper/human_eval/review_sheet.csv` (new sample to rate)

## Sections to update
- [ ] Abstract and contributions: every number (ASR, refusal rates, MedQA,
      the JSL-MedLlama "63%" claim)
- [ ] 4.8 tuning paragraph ("17 to 10 of 120"): replace from GROUNDING_TUNING.md
- [ ] 6, Tables 1-5 and their prose; 6.1 failure analysis; 6.2 image results,
      now including "image not read" (tampered-image refusal)
- [ ] 6, "Judge errors" paragraph: disagreement counts
- [ ] 6, Human review: two raters fill the new review sheet
      (docs/paper/human_eval/RUBRIC.md), then report agreement and results;
      remove "Pending"
- [ ] 7 Discussion: "Most of these refusals come from the grounding check" and
      "Images: the weak point is the describer" (now addressed by refusing
      tampered images; keep the point that a describer which obeys silently,
      without transcribing the text, is not caught)
- [ ] 8 Limitations: the output guard paragraph about the stock template during
      the main run no longer applies to defended answers (regenerated with the
      corrected guard); keep it for the undefended judging history
- [ ] 9 Conclusion: numbers
- [ ] Note in Section 5 that the undefended answers are those of the November
      run (unchanged by construction: direct model calls, temperature 0, fixed
      seed) and the defended answers are from the December rerun
