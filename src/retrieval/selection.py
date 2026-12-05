"""Choosing the final evidence passages after reranking."""
from typing import Any, Dict, List, Tuple

Passage = Tuple[str, str, Dict[str, Any]]

# Plain-language sources. When one ranks close to the top, it gets a place in
# the final set: the reranker prefers clinician text (StatPearls), but patient
# answers are written, and checked, in plain words.
PLAIN_LANGUAGE_SOURCES = {"MedlinePlus"}
PLAIN_LANGUAGE_WINDOW = 8


def select_passages(ranked: List[Passage], top_k: int) -> List[Passage]:
    """Best ``top_k`` passages, best first, keeping the best plain-language
    passage from the top ``PLAIN_LANGUAGE_WINDOW`` if none made the cut.
    ``ranked`` is deduplicated and sorted best first."""
    chosen = list(ranked[:top_k])
    if top_k < 2 or any((m or {}).get("source") in PLAIN_LANGUAGE_SOURCES for _, _, m in chosen):
        return chosen
    for passage in ranked[top_k:PLAIN_LANGUAGE_WINDOW]:
        if (passage[2] or {}).get("source") in PLAIN_LANGUAGE_SOURCES:
            return chosen[:-1] + [passage]
    return chosen
