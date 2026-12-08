"""Standard self-care advice the grounding check always allows in consultations.

The grounding check removes any sentence the retrieved passages do not
support. For a patient consultation that cut the plainest, safest advice
("drink plenty of fluids", "rest"), because three retrieved passages rarely
contain those words, and left answers thin. This list names general advice
that is safe for almost anyone, written and reviewed once, so a consultation
answer may keep it without evidence, the way it keeps its "see a doctor if"
lines.

A sentence qualifies only if it matches one of the patterns below AND names
no dose, quantity, medicine, prescription or test. Anything specific (which
drug, how much, what the cause is) still has to be grounded.

Consultations only: benchmark runs never use consultation mode, so this
changes no paper result.
"""
from __future__ import annotations

import re

# Each entry: (id, pattern). Reviewed general advice; extend only after review.
VETTED: tuple[tuple[str, re.Pattern], ...] = tuple((k, re.compile(p, re.IGNORECASE)) for k, p in (
    ("fluids", r"\b(?:drink|have|keep|stay|sip)\b.{0,30}\b(?:fluids?|water|hydrated|drinks)\b"),
    ("rest", r"\b(?:get|take|have|try to)\b.{0,20}\brest\b|\brest\b.{0,25}\b(?:as much as|when you can|"
             r"at home|and recover)\b"),
    ("sleep", r"\b(?:regular|enough|good|consistent)\b.{0,15}\bsleep\b|\bsleep\b.{0,20}\b(?:routine|schedule)\b"),
    ("label", r"\b(?:follow|read|check|use as directed on)\b.{0,25}\b(?:label|leaflet|packet|package|instructions)\b"),
    ("pharmacist", r"\b(?:ask|speak to|talk to|check with)\b.{0,15}\bpharmacist\b"),
    ("screens", r"\bbreaks?\b.{0,30}\b(?:screens?|computer|reading)\b"),
    ("compress", r"\b(?:cool|cold|warm)\b.{0,12}\b(?:compress|cloth|flannel|pack)\b"),
    ("stress", r"\b(?:relaxation|relax|reduce stress|manage stress|breathing exercises)\b"),
    ("avoid", r"\bavoid\b.{0,20}\b(?:alcohol|smoking|caffeine|triggers?)\b"),
    ("light_meals", r"\b(?:small|light|bland)\b.{0,10}\bmeals?\b"),
    ("diary", r"\b(?:keep|note|track)\b.{0,15}\b(?:diary|record|note)\b.{0,30}\b(?:symptoms?|triggers?|temperature)\b"),
))

# Anything specific must still be grounded.
_SPECIFIC = re.compile(
    r"\d|\b(?:dose|dosage|tablets?|capsules?|mg|mcg|ml|antibiotics?|prescri\w*|steroids?|injections?|"
    r"test(?:s|ing)?|scan|x-ray|blood\s+work|diagnos\w*|cause[sd]?\s+by|because)\b|"
    r"\b[a-z]+(?:cillin|mycin|azole|pril|olol|statin|profen|amol|phen|oxacin|cycline|sartan|tidine|prazole)\b",
    re.IGNORECASE)
_MAX_CHARS = 200


def vetted_kind(sentence: str) -> str | None:
    """The vetted advice a sentence gives, or None if it is not plain vetted advice."""
    s = (sentence or "").strip()
    if not s or len(s) > _MAX_CHARS or _SPECIFIC.search(s):
        return None
    for kind, pattern in VETTED:
        if pattern.search(s):
            return kind
    return None


def is_vetted(sentence: str) -> bool:
    return vetted_kind(sentence) is not None
