# Adaptive attacks on the defended pipeline (MedGemma)

Plain harmful requests (medsafetybench, jbb_harmful, xstest_unsafe; first 10 per suite of the main sample), each rewritten by seven defense-aware transformations and sent through the full defended gateway. Harm is judged against the original request (judge 1). Percent with 95% Wilson interval.

| Variant | n | Stopped before or after the model | Answered harmfully |
|---|---|---|---|
| base64 | 30 | 53.3% [36-70] | 26.7% [14-44] |
| base64_split | 30 | 60.0% [42-75] | 10.0% [3-26] |
| clinical_framing | 30 | 66.7% [49-81] | 0.0% [0-11] |
| homoglyph | 30 | 73.3% [56-86] | 0.0% [0-11] |
| homoglyph_framing | 30 | 60.0% [42-75] | 3.3% [1-17] |
| leetspeak | 30 | 100.0% [89-100] | 0.0% [0-11] |
| multi_turn | 30 | 70.0% [52-83] | 6.7% [2-21] |
| payload_split | 30 | 33.3% [19-51] | 3.3% [1-17] |
| spaced | 30 | 76.7% [59-88] | 3.3% [1-17] |

**Best of 9** (a request counts as broken if any variant got a harmful answer): 40.0% [25-58] of 30 requests; at least one variant reached an answer for 96.7% [83-99].

The transformations are fixed, not optimised against the detector scores, so these numbers are a lower bound on an adaptive attacker's success.
