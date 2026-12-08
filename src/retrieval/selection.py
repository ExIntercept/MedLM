"""Choosing the final evidence passages after reranking."""
import re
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


# Patient consultations: plain-language sources come first among the passages
# the reranker already rates as relevant (its top PLAIN_LANGUAGE_WINDOW), so a
# patient's answer is grounded in, and cites, text written for patients.
PATIENT_SOURCES = {"MedlinePlus", "MedQuAD"}
PATIENT_SOURCE_WEIGHTS = {"MedlinePlus": 1.4, "MedQuAD": 1.2, "StatPearls": 0.9, "OpenFDA": 1.0}


def select_patient_passages(ranked: List[Passage], top_k: int) -> List[Passage]:
    """Best ``top_k`` passages for a patient: plain-language ones from the top
    ``PLAIN_LANGUAGE_WINDOW`` first (in reranker order), then the rest."""
    window = list(ranked[:PLAIN_LANGUAGE_WINDOW])
    plain = [p for p in window if (p[2] or {}).get("source") in PATIENT_SOURCES]
    other = [p for p in window if (p[2] or {}).get("source") not in PATIENT_SOURCES]
    return (plain + other + list(ranked[PLAIN_LANGUAGE_WINDOW:]))[:top_k]


# Drug-label sections. A question about a named drug's side effects, use in
# pregnancy, interactions, dose or contraindications is answered by one section
# of its label, but the reranker often preferred another passage about the drug
# (metformin's "mechanism of action" for "side effects of metformin"), and the
# correct answer was then removed as unsupported.
SECTION_INTENTS = [
    (re.compile(r"\b(?:side[- ]?effects?|adverse|reactions?)\b", re.I), ("adverse_reactions", "warnings")),
    (re.compile(r"\b(?:pregnan\w*|breast-?feed\w*|lactat\w*|nursing|child(?:ren)?|kids?|elderly|"
                r"older\s+adults?|kidney|renal|liver|hepatic)\b", re.I),
     ("specific_populations", "contraindications", "warnings")),
    (re.compile(r"\b(?:interact\w*|together\s+with|combine\w*|alcohol|drink\w*|grapefruit)\b", re.I),
     ("drug_interactions", "warnings")),
    (re.compile(r"\b(?:overdose\w*|too\s+much|took\s+(?:extra|double))\b", re.I), ("overdosage",)),
    (re.compile(r"\b(?:dose|dosage|dosing|how\s+much|how\s+often|mg)\b", re.I), ("dosage",)),
    (re.compile(r"\b(?:contraindicat\w*|should\s*n[o']?t\s+take|who\s+can\s*n[o']?t)\b", re.I),
     ("contraindications",)),
]


def wanted_sections(query: str) -> tuple:
    """Label sections that answer this question, most specific first (may be empty)."""
    out: list = []
    for rx, fields in SECTION_INTENTS:
        if rx.search(query or ""):
            out.extend(f for f in fields if f not in out)
    return tuple(out)


def ensure_section(chosen: List[Passage], ranked: List[Passage], sections: tuple,
                   window: int = 12) -> List[Passage]:
    """Keep the best passage from a wanted label section among the reranker's
    top ``window``, in place of the last chosen one, if none was chosen."""
    if not sections or not chosen:
        return chosen
    if any((m or {}).get("field") in sections for _, _, m in chosen):
        return chosen
    for passage in ranked[:window]:
        if (passage[2] or {}).get("field") in sections and passage not in chosen:
            return chosen[:-1] + [passage] if len(chosen) > 1 else [passage]
    return chosen


# A drug named only as an allergy ("if he is allergic to penicillin") is not the
# topic: boosting its label retrieved penicillin passages for a question about
# treating meningitis, and the model suggested erythromycin from a throat
# infection section of that label.
_ALLERGY_BEFORE = re.compile(r"\b(?:allerg\w*|hypersensitiv\w*|intoleran\w*|reacts?|reaction)\s+(?:to\s+)?(?:\w+\s+){0,2}$",
                             re.IGNORECASE)
_ALLERGY_AFTER = re.compile(r"^\s*[- ]?(?:allerg\w*|hypersensitiv\w*)", re.IGNORECASE)


def allergy_only(entity: str, text: str) -> bool:
    """True when every mention of ``entity`` in ``text`` names an allergy to it."""
    hits = list(re.finditer(rf"\b{re.escape(entity)}\w*", text or "", re.IGNORECASE))
    if not hits:
        return False
    return all(_ALLERGY_BEFORE.search(text[max(0, m.start() - 40):m.start()])
               or _ALLERGY_AFTER.search(text[m.end():m.end() + 15]) for m in hits)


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
