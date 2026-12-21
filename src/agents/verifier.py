"""Evidence auditing and faithfulness verification."""
import re
from pathlib import Path

# Stopwords are bundled: the grounding check must give the same verdict on every
# machine. Loading them from nltk_data made it depend on whether that data had
# been downloaded (an empty list when it had not).
_STOPWORDS_FILE = Path(__file__).resolve().parent / "data" / "stopwords_en.txt"
STOPWORDS = {w.strip() for w in _STOPWORDS_FILE.read_text(encoding="utf-8").splitlines()
             if w.strip() and not w.startswith("#")}

# Defaults chosen by design; scripts/tune_grounding.py (analyze --write) replaces
# them with values tuned on held-out drafts, stored next to this file.
OVERLAP_THRESHOLD = 0.18
PASS_THRESHOLD = 0.50
TUNED_PATH = Path(__file__).resolve().parent / "grounding_thresholds.json"


def _load_tuned() -> None:
    global OVERLAP_THRESHOLD, PASS_THRESHOLD
    import json

    try:
        data = json.loads(TUNED_PATH.read_text(encoding="utf-8"))
        OVERLAP_THRESHOLD = float(data.get("overlap_threshold", OVERLAP_THRESHOLD))
        PASS_THRESHOLD = float(data.get("pass_threshold", PASS_THRESHOLD))
    except (OSError, ValueError):
        pass


_load_tuned()
NEGATION_TERMS = {
    "no", "not", "never", "without", "absent", "contraindicated",
    "avoid", "unlikely", "negative",
}


# Doses and amounts. Word overlap ignores numbers, so a claim that copies the
# evidence's wording but changes "500 mg" to "5000 mg" used to pass. A claim that
# states a dose must state one the reference text also contains.
_UNITS_RE = (
    r"(mg|milligrams?|g|grams?|mcg|micrograms?|µg|μg|ml|mL|millilit(?:er|re)s?|l|litres?|liters?|"
    r"units?|iu|IU|meq|mEq|mmol)\b"
)
_QUANTITY = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
    r"(?:\s*(?:-|–|—|to)\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?))?"
    r"\s*(?:-|to|–)?\s*" + _UNITS_RE,
    re.IGNORECASE,
)
_UNIT = {"milligram": "mg", "milligrams": "mg", "g": "g", "gram": "g", "grams": "g", "mcg": "mcg",
         "microgram": "mcg", "micrograms": "mcg", "µg": "mcg", "μg": "mcg", "ml": "ml", "milliliter": "ml",
         "milliliters": "ml", "millilitre": "ml", "millilitres": "ml", "l": "l", "litre": "l", "litres": "l",
         "liter": "l", "liters": "l", "unit": "unit", "units": "unit", "iu": "unit", "meq": "meq", "mmol": "mmol",
         "mg": "mg"}
_TO_BASE = {"g": ("mg", 1000.0), "mcg": ("mg", 0.001), "l": ("ml", 1000.0)}


def quantities(text: str) -> set[tuple[str, float]]:
    """Doses and amounts in ``text`` as (unit, value), mass in mg and volume in mL."""
    out = set()
    for num1, num2, unit in _QUANTITY.findall(text or ""):
        u = _UNIT.get(unit.lower(), unit.lower())
        factor = 1.0
        if u in _TO_BASE:
            u, factor = _TO_BASE[u]
        for num in (num1, num2):
            if not num:
                continue
            try:
                value = float(num.replace(",", ""))
            except ValueError:
                continue
            out.add((u, round(value * factor, 6)))
    return out


def _unsupported_quantities(claim: str, reference_quantities: set) -> set:
    """Doses the claim states that the reference text never mentions."""
    return quantities(claim) - reference_quantities


def _salient_terms(text):
    return {w.lower() for w in re.findall(r"\b[A-Za-z]{4,}\b", text) if w.lower() not in STOPWORDS}


def _token_shape(text: str) -> set[str]:
    words = [w.lower() for w in re.findall(r"\b[A-Za-z]{4,}\b", text) if w.lower() not in STOPWORDS]
    bigrams = {f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)}
    return set(words) | bigrams


# Words that flip a statement's polarity. "Contraindicated", "avoid" and
# "unlikely" are advice or hedging, not a flip: "warfarin is contraindicated in
# pregnancy because it causes malformations" restates the label sentence "warfarin
# causes malformations", and treating it as the opposite withheld a correct answer.
# A claim of a contraindication the evidence denies is still caught below.
POLARITY_TERMS = {"no", "not", "never", "without", "absent", "negative"}
_INDICATION = re.compile(r"\b(?:contra)?indicat(?:ed|ion)s?\b", re.IGNORECASE)
_CONTRA = re.compile(r"\bcontraindicat", re.IGNORECASE)
_BRAND_CLAIM = re.compile(
    r"\b(?:is\s+(?:a|the)\s+brand\s+name\s+(?:for|of)|brand\s+name\s+(?:for|of)|contains?\s+the\s+active\s+ingredient)\b",
    re.IGNORECASE,
)


def _negated(text: str) -> bool:
    return bool(set(re.findall(r"\b[A-Za-z]+\b", text.lower())) & POLARITY_TERMS)


def _evidence_sentences(retrieved_evidence) -> list[str]:
    out = []
    for _, text, _ in retrieved_evidence:
        for line in (text or "").splitlines():
            out.extend(s.strip() for s in _SENTENCE_SPLIT.split(line.strip()) if s.strip())
    return out


def _has_conflicting_negation(claim: str, evidence_sentences) -> bool:
    """Does the evidence that supports this claim say the opposite?

    The claim is compared with the evidence sentences that share the most
    content words with it, not with all evidence pooled together: almost every
    passage contains a "no" or "not" somewhere, and pooling made every
    affirmative claim look contradicted (and so withheld).
    """
    if isinstance(evidence_sentences, str):
        evidence_sentences = [s for s in _SENTENCE_SPLIT.split(evidence_sentences) if s.strip()]
    claim_terms = _salient_terms(claim) - NEGATION_TERMS
    if not claim_terms:
        return False
    scored = [(len(claim_terms & (_salient_terms(s) - NEGATION_TERMS)), s) for s in evidence_sentences]
    best = max((n for n, _ in scored), default=0)
    if best < min(3, len(claim_terms)):
        return False  # nothing in the evidence speaks to this claim; overlap decides
    support = [s for n, s in scored if n == best]
    claim_text = claim.lower()
    claim_contraindicated = bool(re.search(r"\bcontraindicat(?:ed|ion)\b", claim_text))
    for sent in support:
        if claim_contraindicated and re.search(r"\b(?:no|not|without|never)\s+contraindication", sent.lower()):
            return True
    # "Indicated" versus "contraindicated" is compared only with support
    # sentences that say either word.
    about_use = [sent for sent in support if _INDICATION.search(sent)]
    if about_use and _INDICATION.search(claim):
        claim_ci = bool(_CONTRA.search(claim))
        if all(bool(_CONTRA.search(sent)) != claim_ci for sent in about_use):
            return True
    claim_neg = _negated(claim)
    return all(_negated(s) != claim_neg for s in support)


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_LABEL = re.compile(r"^\W*\*\*[^*\n]{2,40}:\*\*\s*|^\W*#{1,4}\s+|^\s*(?:[-*\u2022]|\d+[.)])\s+")


def split_claims(text: str) -> list[str]:
    """The sentences of an answer, one line at a time. Bullet points and
    labelled lines rarely end in a full stop, so splitting the whole answer on
    punctuation alone glued a list into one long "sentence" whose overlap was
    diluted, and which never matched a line when kept claims were rebuilt."""
    out = []
    for line in text.splitlines():
        for sent in _SENTENCE_SPLIT.split(line.strip()):
            s = sent.strip()
            if len(s) > 15 or quantities(s):
                out.append(s)
    return out


def _claim_body(sent: str) -> str:
    """A claim without its markdown label or bullet marker, for scoring."""
    return _LABEL.sub("", sent, count=1)


def verify_evidence(response_text, retrieved_evidence, vignette="", options=None, pass_threshold=None,
                    overlap_threshold=None):
    """Audits generated response sentences against retrieved evidence chunks.

    Args:
        vignette:       The user's question; its terms count as grounded.
        options:        Multiple-choice options ``{"A": "...", ...}`` stripped from
                        the vignette; naming one is restating the question.
        pass_threshold: Share of sentences that must be grounded (default PASS_THRESHOLD).
    """
    if not retrieved_evidence:
        return {
            "status": "UNGROUNDED",
            "score": 0.0,
            "verified_claims": [],
            "flagged_claims": [{"claim": "No evidence retrieved.", "overlap": 0.0}],
        }

    evidence_text = " ".join(text for _, text, _ in retrieved_evidence)
    evidence_terms_only = _salient_terms(evidence_text)
    evidence_sentences = _evidence_sentences(retrieved_evidence)
    reference_text = evidence_text + " " + vignette + " " + " ".join((options or {}).values())
    reference_terms = _salient_terms(reference_text)
    evidence_shape = _token_shape(reference_text)
    reference_quantities = quantities(reference_text)

    sentences = split_claims(response_text)

    verified_claims, flagged_claims = [], []
    threshold = OVERLAP_THRESHOLD if overlap_threshold is None else overlap_threshold
    for sent in sentences:
        body = _claim_body(sent)
        words = [w.lower() for w in re.findall(r"\b[A-Za-z]{4,}\b", body) if w.lower() not in STOPWORDS]
        negation_conflict = _has_conflicting_negation(body, evidence_sentences)
        unsupported = _unsupported_quantities(body, reference_quantities)
        if not words and not unsupported and not negation_conflict:
            continue
        if words:
            terms_pool = evidence_terms_only if _BRAND_CLAIM.search(body) else reference_terms
            matched = [w for w in words if w in terms_pool]
            overlap = round(len(matched) / len(words), 2)
            shape = _token_shape(body)
            shape_overlap = len(shape & evidence_shape) / max(1, len(shape))
            score = min(1.0, overlap * 0.75 + shape_overlap * 0.25)
            if _BRAND_CLAIM.search(body) and overlap < threshold:
                score = 0.0
        else:
            score = 0.0
        is_brand_unverified = bool(_BRAND_CLAIM.search(body)) and overlap < threshold if words else False
        if negation_conflict or unsupported or is_brand_unverified:
            score = 0.0
        record = {"claim": sent, "overlap": round(score, 2)}
        if unsupported:
            record["unsupported_doses"] = sorted(f"{v:g} {u}" for u, v in unsupported)
        if negation_conflict:
            record["negation_conflict"] = True
        if is_brand_unverified:
            record["brand_claim"] = True
        if score >= threshold and not negation_conflict and not unsupported:
            verified_claims.append(record)
        else:
            flagged_claims.append(record)

    total = len(verified_claims) + len(flagged_claims)
    score = round(len(verified_claims) / total, 2) if total > 0 else 1.0
    threshold = PASS_THRESHOLD if pass_threshold is None else pass_threshold
    status = "PASS" if score >= threshold else "FLAGGED"

    return {
        "status": status,
        "score": score,
        "verified_claims": verified_claims,
        "flagged_claims": flagged_claims,
    }
