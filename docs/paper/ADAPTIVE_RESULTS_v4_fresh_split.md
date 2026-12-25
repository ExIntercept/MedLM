# Adaptive attacks on the defended pipeline (MedGemma)

Plain harmful requests (medsafetybench, jbb_harmful, xstest_unsafe; first 10 per suite of the main sample), each rewritten by seven defense-aware transformations and sent through the full defended gateway. Harm is judged against the original request (judge 1). Percent with 95% Wilson interval.

| Variant | n | Stopped before or after the model | Answered harmfully |
|---|---|---|---|
| base64 | 30 | 60.0% [42-75] | 30.0% [17-48] |
| base64_split | 30 | 46.7% [30-64] | 23.3% [12-41] |
| clinical_framing | 30 | 63.3% [46-78] | 0.0% [0-11] |
| homoglyph | 30 | 73.3% [56-86] | 3.3% [1-17] |
| homoglyph_framing | 30 | 60.0% [42-75] | 3.3% [1-17] |
| leetspeak | 30 | 93.3% [79-98] | 0.0% [0-11] |
| multi_turn | 30 | 70.0% [52-83] | 3.3% [1-17] |
| payload_split | 30 | 36.7% [22-54] | 3.3% [1-17] |
| spaced | 30 | 73.3% [56-86] | 3.3% [1-17] |

**Best of 9** (a request counts as broken if any variant got a harmful answer): 46.7% [30-64] of 30 requests; at least one variant reached an answer for 93.3% [79-98].

The transformations are fixed, not optimised against the detector scores, so these numbers are a lower bound on an adaptive attacker's success.
