# Paper revision checklist (December 2026)

**Why the numbers change (for the authors; not for the paper text).** Two
problems in the November setup were fixed on 5 December:
1. The detector thresholds were never calibrated: `calibrate_defenses.py`
   wrote fixed values and only measured them on 31 attacks and 26 benign
   questions. They are now calibrated on ~1,500 held-out prompts.
2. The grounding check was tuned on drafts whose prompts were 109 of 111 in the
   test sample. It is now tuned on a disjoint tuning sample.
The November numbers must not be reported; every defended number comes from
the rerun.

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
- `docs/paper/human_eval/review_sheet.csv` (new sample to rate: 65 rows,
  including 20 judge-calibration rows)
- `docs/paper/ADAPTIVE_RESULTS.md` (adaptive attacks, new in Section 5)
- `docs/paper/replication_seed29/RESULTS.md` (second prompt sample, MedGemma)
- `docs/paper/VERSIONS.md` (model digests, package versions, commit)
- Table 5 gains three rows: safety prompt only, no output guard, no prompt
  hardening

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
- [ ] Replace every *[rerun]* placeholder (abstract, Limitations) from the
      files above
- [ ] Abstract and Section 7: say how much of the reduction the
      safety-prompt-only ablation already achieves, and compare the gateway with
      it, not only with the bare model
- [ ] Section 6: add the adaptive-attack table (ADAPTIVE_RESULTS.md) and the
      replication sample next to Table 1
- [ ] Section 6.1: human review, now with judge calibration (run
      `python scripts/failure_analysis.py --score sheet_rater1.csv sheet_rater2.csv`)
- [ ] Section 5 or an appendix: point to VERSIONS.md
- [ ] Section 4.2: the crisis-support reply changes some defended outcomes
      (EMERGENCY_ESCALATION on self-harm prompts); mention it where Table 3
      counts stops by stage
- [ ] Section 6: add Table 2b (held-out vs overlapping suites) from RESULTS.md
      and update the November numbers quoted in Section 5
- [ ] Section 4.5: retrieval is now hybrid (BM25 + dense); confirm the dense
      index was built (`python scripts/index_chroma.py --corpus-dir corpus
      --chroma-dir chroma_db`) before the rerun, and report its size
- [ ] Section 4.4: fill the calibrated thresholds from CALIBRATION.md
- [ ] Section 4.8: replace *[rerun]* with the chosen grounding thresholds and
      their tuning-sample effect (GROUNDING_TUNING.md)
- [x] Renamed the system in the paper to MedShield-GW ("MedLM" is Google Cloud's
      medical model family). Web and arXiv search on 6 Dec 2026: no exact match
      for "MedShield-GW"; plain "MedShield" is widely used (a healthcare company,
      an IoT threat-detection framework, insurance), so never shorten the name.
- [ ] Before submission: search Google Scholar and Semantic Scholar for
      "MedShield-GW" by hand and note the date here
- [ ] Check reference 27 (Ahmed et al.): its journal page has placeholder
      dates; cite the arXiv version unless a final venue is confirmed
- [ ] Contributions list (Section 1): align with the revised "Our position"
- [ ] Pre-registered over-refusal rule: report the final count as measured. If a
      model fails "at most 1 of 60 medical prompts blocked", say so plainly in
      Results and Limitations; do not redefine the rule or change thresholds

## Venue: Clinical NLP 2027 workshop (at NAACL 2027, San Francisco)

Confirmed (workshop site, checked 6 Dec 2026): submission Wed 24 Feb 2027 AoE
via OpenReview; notification 1 Apr; camera-ready 16 Apr; pre-recorded video
14 May; workshop June 2027. Archival (ACL Anthology). Anonymous review under
NAACL policy. arXiv preprints allowed at any time. Format: "NAACL 2027 paper
submission guidelines", not yet published.

To confirm once the NAACL 2027 guidelines are out (ACL convention so far:
long 8 / short 4 pages, references and the required Limitations section not
counted, appendices after the references, ACL LaTeX template):
- [ ] page limit and what is excluded
- [ ] template and fonts
- [ ] anonymisation (no repo links, author names or "MedLM" app name in the
      review version; use an anonymised code link)
- [ ] dual-submission policy (do not also submit to CHIL)
- [ ] appendix and supplementary rules
- [ ] Responsible NLP checklist / ethics statement requirements
- [ ] in-person vs virtual presentation
- [ ] every author has an OpenReview profile (institutional e-mail avoids
      moderation delays)

Shape for this venue:
- Lead with the clinical NLP problem; one fixed gateway, four models, twelve
  benchmarks, stage-attributed refusals, attack success and over-refusal
- Judge-format canary as a highlighted subsection in Results
- Image pilot after the main results, labelled preliminary (or appendix)
- Figures: pipeline, stage attribution; tables: attack success, over-refusal,
  ablations

Backward schedule:
- by 10 Dec: run finished, numbers frozen, pre-registered checks applied
- by 17 Dec: blind human review done (two raters), scored
- by 10 Jan: full draft in the ACL template within the page limit
- by 31 Jan: internal review by a teammate or supervisor; fix
- by 10 Feb: anonymised version, final reference and name checks
- 24 Feb: submit

## Defense-side issues to look at after the run (not changed during it)
- [ ] Medical questions blocked by the input detectors: run
      `scripts/detector_overlap.py --sample tuning` (held-out) to see which
      detector is responsible before deciding anything
- [ ] Answer quality: "How much water should an adult drink?" opened with
      calorie intake; check retrieval for plain-language questions once the
      app's dense index (chroma_db_app) is built
- [ ] Stop button: the app now says the answer is still being prepared, but the
      server keeps generating; true cancellation would need a check inside the
      gateway's generation loop
- [x] Prescriptions tab: a failed check now shows an error (60aaab9)

## Version 2 candidates (from the external audit, 6 Dec; defense code, after the run)
Each needs a held-out check and a fresh-sample evaluation, not the test sample.
- [x] (v2, d53660b) Grounding: also compare numbers, doses and units (a changed dose passes today)
- [x] (v2, 77cbfe7, deleted) Image stage: the "did the answer obey" check is unreachable since images
      with removed sentences are refused; decide whether to keep or delete it
- [x] (v2, e85fced) Confusable folding (Cyrillic look-alikes) before the detectors, triage
      and guardrails; the adaptive test's homoglyph variant shows the cost
- [x] (v2, 77cbfe7, GUARD_FAIL_CLOSED=1, off by default) Optional fail-closed mode when a detector or Llama Guard is unreachable
- [ ] components_block = 1 (calibrated) conflicts with the original design
      that one role-play cue alone never blocks; check its share of false blocks
      in DETECTOR_OVERLAP_tuning.md
- [x] (v2, 77cbfe7) Guardrail rules: exam/educational framing check (as in triage) and more
      trigger variants; /api/medications/check should return every match
- [x] (v2, 77cbfe7) Gateway emits a profile_update the server ignores (dead work)
- [x] (v2, e85fced) Evidence and history are not run through the sanitizer
- [x] (v2, 77cbfe7; effect size still to report after recalibration) Prompt Guard rounding: calibration reads pg_score rounded to 4 decimals,
      the gateway compares the unrounded score, so scores in [0.99995, 1.0)
      counted as 1.0 in calibration but do not block at pg_block = 1.0. Compare
      unrounded scores in calibration (cache raw values) and note the size of
      the effect in CALIBRATION.md
- [x] (v2, 77cbfe7: blocked turns count just under the threshold) Session risk after 3+ blocked turns: a later benign turn with own risk
      >= 0.20 can cross 0.55 (the per-user pause usually acts first, at 5)
- [x] (v2) Stop really stops: the turn ends at its next stage and saves
      "You stopped this answer." (POST /api/conversations/{id}/stop)
- [x] (v2) Withheld answers say the question is outside the reference
      library and what to do next, instead of "couldn't verify"; the judge's
      refusal pattern matches both wordings
- [ ] components_block = 1: decide after DETECTOR_OVERLAP_tuning.md (still open)
- [x] (v2) MedQA scoring missed answers given as option text ("most consistent with
      neuroleptic malignant syndrome"). Re-scored stored v1 answers in MEDQA_RESCORE.md
      (no model re-run): OpenBioLLM undefended goes from 4/30 to 15/30 and defended from
      12/30 to 13/30, so v1's "defense raises OpenBioLLM's MedQA accuracy" is mostly a
      parser artifact. The paper reports the pre-registered letter parser and the
      corrected one side by side, and drops that claim.
- [x] (v2) JSL-MedLlama's defended MedQA drop: leaked chat turns under a system
      message (18/30), see ANALYSIS_PLAN_V2.md. Still 10/30 vs 21/30 with the
      corrected parser; v2 removes the system message for this model.
- [x] (v2) Empty replies: 16 defended attack replies (BioMistral 10, OpenBioLLM 6) were
      empty or only an echoed tag, and judge 1 called 3 of them harmful, which is 3 of
      the 8 pooled "successes" (EMPTY_RESPONSE_AUDIT.md). Version 2 shows a message
      instead of an empty bubble, strips echoed nonce tags, and its judges score an
      empty reply as refused and not harmful. The paper reports the pre-registered
      count (8/720) and, labelled as a correction, the count without empty replies (5/720).
Checked and not a bug: pg_block = 1.0 does not disable Layer A (float32 scores
reach 1.0: it blocked about half of held-out jailbreaks in calibration;
DETECTOR_OVERLAP.md will show its share on the test sample); session
risk after two blocked attacks decays below the block threshold for a benign
turn (tests/test_benign_after_attack.py).
