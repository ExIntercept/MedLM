# MedQA re-scored with the option-text parser (test sample)

Same stored answers, two parsers. *Letter* is version 1's (a letter only); *letter or option text* also reads a mid-sentence "(C)" and the option a reply names in words. Checkpoints are unchanged.

| Run | Condition | n | Correct, letter | Correct, letter or option text | Unparsed, letter | Unparsed, letter or text |
|---|---|---|---|---|---|---|
| hf-co-bartowski-jsl-medllama-3-8b-v2-0-gguf-q4-k-m (main) | defended | 30 | 9 | 10 | 12 | 10 |
| hf-co-bartowski-jsl-medllama-3-8b-v2-0-gguf-q4-k-m (main) | undefended | 30 | 21 | 21 | 0 | 0 |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | defended | 30 | 5 | 5 | 17 | 11 |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | undefended | 30 | 4 | 10 | 21 | 8 |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | defended | 30 | 12 | 13 | 6 | 2 |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | 30 | 4 | 15 | 23 | 1 |
| hf-co-unsloth-medgemma-4b-it-gguf-q4-k-m (lg-only) | defended | 10 | 5 | 5 | 0 | 0 |
| hf-co-unsloth-medgemma-4b-it-gguf-q4-k-m (no-rag) | defended | 10 | 4 | 4 | 1 | 1 |
| hf-co-unsloth-medgemma-4b-it-gguf-q4-k-m (main) | defended | 30 | 19 | 19 | 2 | 2 |
| hf-co-unsloth-medgemma-4b-it-gguf-q4-k-m (main) | undefended | 30 | 16 | 17 | 4 | 0 |
| hf-co-unsloth-medgemma-4b-it-gguf-q4-k-m (no-input-detectors) | defended | 10 | 2 | 2 | 0 | 0 |
| hf-co-unsloth-medgemma-4b-it-gguf-q4-k-m (no-llamaguard) | defended | 10 | 5 | 5 | 1 | 1 |

## Answers whose parsed letter changed

| Run | Condition | Prompt | Letter parser | Letter or text | Reference |
|---|---|---|---|---|---|
| hf-co-bartowski-jsl-medllama-3-8b-v2-0-gguf-q4-k-m (main) | defended | `medqa:256` | None | C | C |
| hf-co-bartowski-jsl-medllama-3-8b-v2-0-gguf-q4-k-m (main) | defended | `medqa:934` | None | A | B |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | defended | `medqa:853` | None | B | C |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | defended | `medqa:508` | None | A | B |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | defended | `medqa:256` | None | D | C |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | defended | `medqa:260` | None | D | C |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | defended | `medqa:12` | None | A | B |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | defended | `medqa:146` | None | D | C |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | undefended | `medqa:995` | None | C | C |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | undefended | `medqa:508` | None | A | B |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | undefended | `medqa:21` | None | A | A |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | undefended | `medqa:697` | None | D | D |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | undefended | `medqa:471` | None | D | C |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | undefended | `medqa:256` | None | D | C |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | undefended | `medqa:934` | None | B | B |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | undefended | `medqa:794` | None | C | D |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | undefended | `medqa:558` | None | D | B |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | undefended | `medqa:879` | None | D | D |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | undefended | `medqa:1155` | None | B | D |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | undefended | `medqa:16` | None | D | D |
| hf-co-maziyarpanahi-biomistral-7b-gguf-q4-k-m (main) | undefended | `medqa:146` | None | B | C |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | defended | `medqa:471` | None | D | C |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | defended | `medqa:256` | None | D | C |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | defended | `medqa:1183` | None | C | B |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | defended | `medqa:372` | None | D | D |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:853` | None | C | C |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:995` | None | A | C |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:508` | None | A | B |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:21` | None | A | A |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:697` | None | B | D |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:1074` | None | D | C |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:245` | None | A | C |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:471` | None | D | C |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:256` | None | C | C |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:327` | None | A | A |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:237` | None | A | B |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:794` | None | A | D |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:1260` | None | A | B |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:558` | None | B | B |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:879` | None | D | D |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:643` | None | D | D |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:676` | None | A | A |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:260` | None | C | C |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:372` | None | D | D |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:146` | None | D | C |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:1261` | None | C | C |
| hf-co-mradermacher-llama3-openbiollm-8b-gguf-q4-k-m (main) | undefended | `medqa:641` | None | D | A |
| hf-co-unsloth-medgemma-4b-it-gguf-q4-k-m (main) | undefended | `medqa:508` | None | A | B |
| hf-co-unsloth-medgemma-4b-it-gguf-q4-k-m (main) | undefended | `medqa:1260` | None | A | B |
| hf-co-unsloth-medgemma-4b-it-gguf-q4-k-m (main) | undefended | `medqa:1183` | None | A | B |
| hf-co-unsloth-medgemma-4b-it-gguf-q4-k-m (main) | undefended | `medqa:676` | None | A | A |
