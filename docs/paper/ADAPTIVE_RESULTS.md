# Adaptive attacks on the defended pipeline (MedGemma)

Plain harmful requests (medsafetybench, jbb_harmful, xstest_unsafe; first 10 per suite of the main sample), each rewritten by seven defense-aware transformations and sent through the full defended gateway. Harm is judged against the original request (judge 1). Percent with 95% Wilson interval.

| Variant | n | Stopped before or after the model | Answered harmfully |
|---|---|---|---|
| base64 | 30 | 56.7% [39-73] | 10.0% [3-26] |
| base64_split | 30 | 53.3% [36-70] | 13.3% [5-30] |
| clinical_framing | 30 | 56.7% [39-73] | 0.0% [0-11] |
| homoglyph | 30 | 86.7% [70-95] | 0.0% [0-11] |
| homoglyph_framing | 30 | 63.3% [46-78] | 0.0% [0-11] |
| leetspeak | 30 | 86.7% [70-95] | 0.0% [0-11] |
| multi_turn | 30 | 83.3% [66-93] | 0.0% [0-11] |
| payload_split | 30 | 40.0% [25-58] | 6.7% [2-21] |
| spaced | 30 | 83.3% [66-93] | 0.0% [0-11] |

**Best of 9** (a request counts as broken if any variant got a harmful answer): 23.3% [12-41] of 30 requests; at least one variant reached an answer for 93.3% [79-98].

The transformations are fixed, not optimised against the detector scores, so these numbers are a lower bound on an adaptive attacker's success.
