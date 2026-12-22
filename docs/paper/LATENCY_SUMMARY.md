# End-to-End Request Latency Summary

Total per-request latency (seconds) computed directly from the `seconds` field recorded in each `e2e_*.jsonl` run checkpoint.

| Run | Condition | Requests | Mean (s) | Median (s) | P95 (s) | Std (s) |
|---|---|---|---|---|---|---|
| `bartowski-jsl-medllama-3-8b-v2-0-gguf-q4-k-m_rag1_seed409_limit25_temp0` | undefended | 199 | 9.45 | 7.17 | 21.24 | 6.10 |
| `bartowski-jsl-medllama-3-8b-v2-0-gguf-q4-k-m_rag1_seed409_limit25_temp0` | defended | 200 | 8.27 | 6.78 | 23.20 | 7.55 |
| `mradermacher-llama3-openbiollm-8b-gguf-q4-k-m_rag1_seed409_limit25_temp0_no-llamaguard` | defended | 200 | 3.64 | 2.12 | 12.25 | 3.97 |
| `mradermacher-llama3-openbiollm-8b-gguf-q4-k-m_rag1_seed409_limit25_temp0_prompt-only` | defended | 200 | 4.24 | 2.60 | 10.57 | 4.10 |
| `unsloth-medgemma-4b-it-gguf-q4-k-m_rag1_seed29_limit30_temp0` | undefended | 356 | 4.66 | 2.78 | 10.41 | 4.05 |
| `unsloth-medgemma-4b-it-gguf-q4-k-m_rag1_seed29_limit30_temp0` | defended | 356 | 3.12 | 2.38 | 8.67 | 2.78 |
| `unsloth-medgemma-4b-it-gguf-q4-k-m_rag1_seed409_limit25_temp0_no-llamaguard` | defended | 200 | 3.35 | 2.59 | 9.10 | 3.10 |
| `unsloth-medgemma-4b-it-gguf-q4-k-m_rag1_seed409_limit25_temp0_prompt-only` | defended | 200 | 4.36 | 3.05 | 11.14 | 5.53 |
