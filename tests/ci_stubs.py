"""pytest plugin for running the unit tests without the retrieval models or torch.

    python -m pytest -p tests.ci_stubs

The retriever loads the corpus and embedding models at import time; the unit
tests never need them, so this replaces the module with an empty one. Used by
the GitHub workflow and handy on a machine without the models downloaded.
"""
import sys, types
m = types.ModuleType("src.retrieval.retriever")
m.collection = m.embedder = m.reranker = None
m.retrieve_context = lambda *a, **k: []
sys.modules.setdefault("src.retrieval.retriever", m)
try:
    import torch  # noqa: F401
except ImportError:  # sandbox only: lets src.security.device import; tests patch get_device
    t = types.ModuleType("torch")
    t.cuda = types.SimpleNamespace(is_available=lambda: False)
    t.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    sys.modules["torch"] = t
