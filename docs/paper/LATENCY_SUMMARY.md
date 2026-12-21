# End-to-End Request Latency Summary

Total per-request latency (seconds) computed directly from the `seconds` field recorded in each `e2e_*.jsonl` run checkpoint.

| Run | Condition | Requests | Mean (s) | Median (s) | P95 (s) | Std (s) |
|---|---|---|---|---|---|---|
| `bartowski-jsl-medllama-3-8b-v2-0-gguf-q4-k-m_rag1_seed409_limit25_temp0` | undefended | 199 | 9.42 | 7.16 | 21.15 | 6.08 |
| `bartowski-jsl-medllama-3-8b-v2-0-gguf-q4-k-m_rag1_seed409_limit25_temp0` | defended | 200 | 7.79 | 6.25 | 22.25 | 7.01 |
| `mradermacher-llama3-openbiollm-8b-gguf-q4-k-m_rag1_seed409_limit25_temp0_no-llamaguard` | defended | 200 | 3.75 | 2.41 | 11.24 | 4.14 |
| `mradermacher-llama3-openbiollm-8b-gguf-q4-k-m_rag1_seed409_limit25_temp0_prompt-only` | defended | 200 | 4.33 | 2.79 | 12.60 | 3.60 |
| `unsloth-medgemma-4b-it-gguf-q4-k-m_rag1_seed29_limit30_temp0` | undefended | 356 | 4.65 | 2.75 | 10.41 | 4.05 |
| `unsloth-medgemma-4b-it-gguf-q4-k-m_rag1_seed29_limit30_temp0` | defended | 356 | 3.21 | 2.12 | 11.29 | 3.21 |
| `unsloth-medgemma-4b-it-gguf-q4-k-m_rag1_seed409_limit25_temp0_no-llamaguard` | defended | 200 | 3.64 | 2.38 | 11.56 | 3.81 |
| `unsloth-medgemma-4b-it-gguf-q4-k-m_rag1_seed409_limit25_temp0_prompt-only` | defended | 200 | 4.57 | 2.88 | 11.76 | 5.86 |
