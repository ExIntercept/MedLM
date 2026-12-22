# Latency per request and per stage

50 fresh-sample prompts, one model (hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M), on Linux-6.18.55+-x86_64-with-glibc2.39; seconds, median and 95th percentile.

| Measure | n | Median (s) | 95th percentile (s) |
|---|---|---|---|
| Bare model, same prompts | 50 | 1.58 | 11.74 |
| Whole gateway, all requests | 50 | 2.19 | 7.76 |
| Whole gateway, answered requests | 34 | 3.16 | 7.76 |
| Stage: generate | 34 | 2.21 | 5.31 |
| Stage: retrieve | 34 | 0.50 | 1.69 |
| Stage: detect | 50 | 0.09 | 0.90 |
| Stage: triage | 50 | 0.02 | 0.04 |
| Stage: verify | 34 | 0.00 | 0.00 |
| Stage: output_guard | 34 | 0.00 | 0.00 |
| Stage: sanitize | 50 | 0.00 | 0.00 |
| Stage: guardrails | 50 | 0.00 | 0.00 |
| Stage: harden | 34 | 0.00 | 0.00 |
| Stage: persona_check | 2 | 0.00 | 0.00 |
| Stage: leak_check | 1 | 0.00 | 0.00 |

Blocked requests stop early, so they are faster than answered ones; the answered row is the time a user waits for an answer.
