"""Choosing the final evidence passages after reranking."""
from typing import Any, Callable, Dict, List, Tuple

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


RRF_K = 60


def fuse(ranked_lists: List[List[Passage]], weight: Callable[[Dict[str, Any]], float],
         limit: int = 35) -> List[Passage]:
    """Reciprocal-rank fusion of several best-first lists.

    Passages are matched by ``str(chunk_id)``: BM25 reads ids from the corpus
    table (often integers) while the dense index stores them as strings, and a
    passage found by both must add up its two scores, not appear twice.
    ``weight(meta)`` scales each contribution (source authority, title match).
    """
    scores: Dict[str, float] = {}
    lookup: Dict[str, Passage] = {}
    for ranked in ranked_lists:
        for rank, (cid, text, meta) in enumerate(ranked):
            key = str(cid)
            scores[key] = scores.get(key, 0.0) + weight(meta or {}) / (RRF_K + rank + 1)
            lookup.setdefault(key, (key, text, meta))
    best = sorted(scores, key=scores.get, reverse=True)[:limit]
    return [lookup[k] for k in best]
