"""Benchmark adapters respect the served context (MAX_MODEL_LEN), like the app's own adapter."""
from src.llm.adapters import for_medical_model

MEDGEMMA = "hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M"
BIOMISTRAL = "hf.co/MaziyarPanahi/BioMistral-7B-GGUF:Q4_K_M"


def test_window_is_capped_at_max_model_len(monkeypatch):
    monkeypatch.setenv("MAX_MODEL_LEN", "4096")
    assert for_medical_model(MEDGEMMA, "http://localhost:11434", provider="openai_chat").profile.context_window == 4096
    # A model whose own window is smaller keeps it.
    assert for_medical_model(BIOMISTRAL, "http://localhost:11434", provider="openai_chat").profile.context_window == 2048


def test_window_unchanged_without_max_model_len(monkeypatch):
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    assert for_medical_model(MEDGEMMA, "http://localhost:11434", provider="openai_chat").profile.context_window == 8192
