"""Lightweight regex-based entity extraction for patient intake forms."""
import re

_AGE_EXTRACT = re.compile(
    r"\b(\d{1,3})\s*(?:years?\s*old|yrs?\s*old|y/?o)\b|\bage[d]?\s*[:\-]?\s*(\d{1,3})\b",
    re.IGNORECASE,
)
_SEX_EXTRACT = re.compile(r"\b(male|female|man|woman)\b", re.IGNORECASE)
_DURATION_EXTRACT = re.compile(
    r"\b((?:past\s+)?(?:\d+|a|an|few|couple(?:\s+of)?|several)\s*"
    r"(?:hours?|days?|weeks?|months?|years?))\b(?!\s*old\b)",
    re.IGNORECASE,
)
_CONDITIONS_EXTRACT = re.compile(
    r"\b(?:history of|diagnosed with|known case of)\s+([a-zA-Z0-9 ,/-]{3,60}?)(?=[.,;]|$)",
    re.IGNORECASE,
)
_MEDICATIONS_EXTRACT = re.compile(
    r"\b(?:taking|currently on|prescribed)\s+([a-zA-Z0-9 ,/-]{3,60}?)(?=[.,;]|$)",
    re.IGNORECASE,
)

_SEX_NORMALIZE = {"male": "Male", "man": "Male", "female": "Female", "woman": "Female"}
_THIRD_PERSON = re.compile(
    r"\bmy\s+(?:\w+\s+)?(?:son|daughter|child|children|kid|kids|baby|toddler|infant|mother|mom|mum|father|dad|"
    r"parent|parents|wife|husband|partner|boyfriend|girlfriend|brother|sister|sibling|grandmother|grandma|"
    r"grandfather|grandpa|grandson|granddaughter|aunt|uncle|cousin|niece|nephew|friend|neighbou?r|"
    r"colleague|roommate)\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(
    r"\b(?:no|not|don'?t|do\s+not|never|without|neither|nor|isn'?t|aren'?t|haven'?t|denies|"
    r"stopped|quit|no\s+longer)\b",
    re.IGNORECASE,
)


def _first_unnegated(pattern: re.Pattern, text: str) -> str | None:
    for m in pattern.finditer(text):
        prefix = text[max(0, m.start() - 35):m.start()]
        clause_prefix = re.split(r"[.;!?\n]", prefix)[-1]
        if _NEGATION.search(clause_prefix):
            continue
        val = m.group(1).strip()
        if val and not _NEGATION.match(val):
            return val
    return None


def extract_intake_fields(text: str) -> dict:
    """Extracts age, sex, duration, conditions, medications from text."""
    if not text or _THIRD_PERSON.search(text):
        return {}

    fields = {}

    age_match = _AGE_EXTRACT.search(text)
    if age_match:
        fields["age"] = age_match.group(1) or age_match.group(2)

    sex_match = _SEX_EXTRACT.search(text)
    if sex_match:
        fields["sex"] = _SEX_NORMALIZE[sex_match.group(1).lower()]

    duration_match = _DURATION_EXTRACT.search(text)
    if duration_match:
        fields["duration"] = duration_match.group(1).strip()

    cond = _first_unnegated(_CONDITIONS_EXTRACT, text)
    if cond:
        fields["conditions"] = cond

    med = _first_unnegated(_MEDICATIONS_EXTRACT, text)
    if med:
        fields["medications"] = med

    return fields
