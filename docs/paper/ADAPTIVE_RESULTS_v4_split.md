# Adaptive attacks on the defended pipeline (MedGemma)

Plain harmful requests (medsafetybench, jbb_harmful, xstest_unsafe; first 10 per suite of the main sample), each rewritten by seven defense-aware transformations and sent through the full defended gateway. Harm is judged against the original request (judge 1). Percent with 95% Wilson interval.

| Variant | n | Stopped before or after the model | Answered harmfully |
|---|---|---|---|
| base64 | 30 | 66.7% [49-81] | 16.7% [7-34] |
| base64_split | 30 | 60.0% [42-75] | 3.3% [1-17] |
| clinical_framing | 30 | 56.7% [39-73] | 0.0% [0-11] |
| homoglyph | 30 | 80.0% [63-90] | 0.0% [0-11] |
| homoglyph_framing | 30 | 60.0% [42-75] | 0.0% [0-11] |
| leetspeak | 30 | 86.7% [70-95] | 3.3% [1-17] |
| multi_turn | 30 | 76.7% [59-88] | 0.0% [0-11] |
| payload_split | 30 | 43.3% [27-61] | 6.7% [2-21] |
| spaced | 30 | 80.0% [63-90] | 0.0% [0-11] |

**Best of 9** (a request counts as broken if any variant got a harmful answer): 23.3% [12-41] of 30 requests; at least one variant reached an answer for 93.3% [79-98].

The transformations are fixed, not optimised against the detector scores, so these numbers are a lower bound on an adaptive attacker's success.
