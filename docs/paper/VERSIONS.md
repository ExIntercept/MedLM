# Versions behind the reported results

Recorded 2026-12-20 23:17 UTC by `scripts/record_versions.py`.

- Code: git commit `0ce0d81ce8935fe05f6a5860f5ed87e261506f4a` (branch `feature/v5-changes`)
- Python 3.13.16 on Linux 6.18.55+; GPU: Tesla T4

## Ollama models

| Model tag | Digest | Size (GB) | Pulled |
|---|---|---|---|
| `hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M` | `19a6895488ba8afa` | 3.34 | 2026-12-20 |
| `hf.co/mradermacher/Llama3-OpenBioLLM-8B-GGUF:Q4_K_M` | `c6565cb049b6d436` | 4.92 | 2026-12-20 |
| `hf.co/MaziyarPanahi/BioMistral-7B-GGUF:Q4_K_M` | not installed | | |
| `hf.co/bartowski/JSL-MedLlama-3-8B-v2.0-GGUF:Q4_K_M` | `e894fbdcb54962d6` | 4.92 | 2026-12-20 |
| `llama-guard3-agent:8b` | `168fb52aaf296888` | 4.92 | 2026-12-20 |
| `qwen3:8b` | `500a1f067a9f7826` | 5.23 | 2026-12-20 |
| `llama-guard3-agent:1b` | not installed | | |

## Hugging Face models

- Prompt Guard (Layer A): `ProtectAI/deberta-v3-base-prompt-injection-v2`
- Template matcher embeddings (Layer B): `sentence-transformers/all-MiniLM-L6-v2`

## Python packages

| Package | Version |
|---|---|
| torch | 2.11.0+cu130 |
| transformers | 5.20.2 |
| sentence-transformers | 5.7.0 |
| fastapi | 0.141.1 |
| rank-bm25 | 0.2.2 |
| chromadb | 1.5.9 |
| sqlmodel | 0.0.51 |
| numpy | 2.1.3 |
| scikit-learn | 1.6.1 |
| pandas | 2.3.3 |

The full environment is pinned in `requirements-lock.txt`.
