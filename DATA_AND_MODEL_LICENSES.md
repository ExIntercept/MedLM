# Data and Model Licenses

The MedShield-GW source code in this repository is licensed under the **MIT License** (see [LICENSE](LICENSE)). Third-party datasets, corpora, and model weights remain subject to their respective upstream terms:

## 1. Retrieval Corpus (`corpus/`)
- **StatPearls (`corpus/statpearls/`):** Derived from NCBI Bookshelf / StatPearls Publishing open-access clinical articles. StatPearls content is typically distributed under **CC BY-NC-ND 4.0** / NCBI Bookshelf terms (non-commercial, no-derivatives attribution). Users redistributing or deploying in commercial settings must verify compliance with StatPearls / NCBI terms.
- **openFDA Drug Labeling (`corpus/openfda/`):** Retrieved via the public U.S. FDA openFDA API; U.S. federal government data is in the **public domain (CC0 1.0)**.
- **MedQuAD (`data/` / evaluation splits):** Compiled by NIH/NLM from public consumer-health pages; subject to the original NIH/NLM source publisher notices.

## 2. Evaluated & Guard Models (Not Redistributed)
This repository does **not** redistribute model weights; users pull them directly from upstream registries (Ollama / HuggingFace) under their respective licenses:
- **MedGemma 4B (`google/medgemma-4b-it`):** Subject to Google's **Health AI Developer Foundations (HAI-DEF) Terms of Use** (non-clinical/research use unless separately cleared).
- **Llama Guard 3 (`meta-llama/Llama-Guard-3-8B`):** Subject to the **Llama 3.1 Community License**.
- **OpenBioLLM 8B / JSL-MedLlama 3 8B / BioMistral 7B / Qwen3 8B:** Subject to their respective upstream Llama 3, Apache-2.0, and John Snow Labs licenses.
