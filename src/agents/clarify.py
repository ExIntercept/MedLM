"""Ask a few questions before answering a new symptom complaint.

A doctor hearing "I've had a headache" asks how long, how bad and whether any
warning signs are present before giving advice. This module decides, with
plain rules rather than the model, whether a patient's message is such a
complaint and which of those details are still missing.

Used only on the patient chat path, after the security stages have passed and
emergency triage has had its chance to escalate. The gateway calls it only
when the server asks; benchmark runs never pass it, so their prompts and
outputs are unchanged.

Not asked when:
* the message asks a direct factual or medication question ("can I take...")
  - answering is more useful than questioning;
* it is about someone else or reads like an exam case;
* the patient asks for a straight answer ("just tell me");
* enough is already known (fewer than two key details missing).
"""
from __future__ import annotations

import re
from typing import Any, Optional

from src.records.health_record import about_someone_else, extract_health_facts

# Up to three questions chosen by priority, plus the warning-signs question,
# which is always kept when it is still unanswered.
MAX_QUESTIONS = 4


def _q(qid: str, label: str, text: str, options: list[str], known: str, kind: str = "choice") -> dict:
    """A symptom-specific question; ``known`` matches messages that already answer it."""
    return {"id": qid, "label": label, "text": text, "options": options, "kind": kind,
            "known": re.compile(known, re.IGNORECASE)}


# What a doctor would ask next for each symptom group, most useful first.
_SPECIFIC: dict[str, list[dict]] = {
    "headache": [
        _q("location", "Where", "Where is the pain?",
           ["One side", "Both sides or all over", "Forehead or behind the eyes", "Back of the head"],
           r"\b(?:one\s+side|both\s+sides|forehead|temples?|behind\s+(?:my|the)\s+eyes?|back\s+of\s+(?:my|the)\s+head|all\s+over)\b"),
        _q("with", "Along with it", "Is anything else happening with it?",
           ["Nausea or light hurts my eyes", "Blocked nose or a cold", "Stress or poor sleep", "Nothing else"],
           r"\b(?:nause\w*|light|sensitiv\w*|blocked\s+nose|congest\w*|a\s+cold|stress\w*|sleep\w*)\b"),
    ],
    "chest": [
        _q("character", "Feels like", "What does it feel like?",
           ["Tight or pressing", "Sharp, worse when I breathe in", "Burning, after eating", "Sore when I press on it"],
           r"\b(?:tight\w*|pressure|pressing|squeez\w*|sharp|stabbing|burning|heartburn|tender)\b"),
        _q("when", "Happens", "When does it happen?",
           ["During activity", "At rest", "After meals", "When I move or breathe in"],
           r"\b(?:exercis\w*|running|walking|stairs|at\s+rest|after\s+(?:eating|meals?)|breath(?:e|ing)\s+in)\b"),
    ],
    "breathing": [
        _q("when", "Breathless", "When are you short of breath?",
           ["Only when active", "At rest too", "When lying flat", "At night"],
           r"\b(?:exert\w*|exercis\w*|stairs|walking|at\s+rest|lying|at\s+night)\b"),
        _q("lungs", "Lung history", "Do you have asthma or another lung condition?",
           ["Asthma", "COPD", "Another lung condition", "No"],
           r"\b(?:asthma|copd|emphysema|bronchitis|lung\s+condition)\b"),
    ],
    "cough": [
        _q("type", "Cough type", "Is it dry, or are you bringing up phlegm?",
           ["Dry", "Clear or white phlegm", "Yellow or green phlegm"],
           r"\b(?:dry|phlegm|mucus|sputum|productive|chesty)\b"),
        _q("with", "Along with it", "Do you have any of these with it?",
           ["Fever", "Runny or blocked nose", "Sore throat", "None of these"],
           r"\b(?:fever|temperature|runny|blocked\s+nose|sore\s+throat|a\s+cold)\b"),
    ],
    "fever": [
        _q("height", "Temperature", "How high has it been?",
           ["Under 38 °C (100.4 °F)", "38–39 °C", "Over 39 °C (102.2 °F)", "Not measured"],
           r"\b\d{2,3}(?:\.\d)?\s*°?\s*[cf]\b|\b(?:degrees?|high\s+fever|low[- ]grade)\b"),
        _q("with", "Along with it", "Any other symptoms with the fever?",
           ["Cough or sore throat", "Burning when I pee", "Diarrhoea or vomiting", "None of these"],
           r"\b(?:cough\w*|sore\s+throat|urin\w*|pee|diarrh\w*|vomit\w*|rash)\b"),
    ],
    "stomach": [
        _q("location", "Where", "Where in your tummy is it?",
           ["Upper middle", "Upper right", "Upper left", "Lower right", "Lower left", "All over"],
           r"\b(?:upper|lower|right|left|middle|belly\s+button|navel|all\s+over)\b"),
        _q("with", "Along with it", "Is anything else happening?",
           ["Vomiting", "Diarrhoea", "Constipation", "Nothing else"],
           r"\b(?:vomit\w*|diarrh\w*|constipat\w*|loose\s+stools?)\b"),
    ],
    "urinary": [
        _q("what", "Noticing", "What are you noticing?",
           ["Burning or pain when I pee", "Going more often", "Both", "Something else"],
           r"\b(?:burn\w*|sting\w*|pain\w*|frequen\w*|more\s+often|urgen\w*)\b"),
    ],
    "skin": [
        _q("feel", "Feels", "Is it itchy or painful?", ["Itchy", "Painful", "Both", "Neither"],
           r"\b(?:itch\w*|pain\w*|sore|burn\w*|sting\w*)\b"),
        _q("where", "Where", "Where is it?", ["Face", "Arms or legs", "Body", "Several places"],
           r"\b(?:face|arms?|legs?|hands?|feet|chest|back|body|neck|scalp|all\s+over)\b"),
    ],
    "dizziness": [
        _q("type", "Feels like", "What does it feel like?",
           ["The room is spinning", "Light-headed or about to faint", "Unsteady on my feet"],
           r"\b(?:spin\w*|light-?headed|faint\w*|unsteady|off\s+balance|vertigo)\b"),
        _q("when", "Happens", "When does it happen?",
           ["When I stand up", "When I move my head", "All the time"],
           r"\b(?:stand\w*|get(?:ting)?\s+up|(?:turn|mov)\w*\s+(?:my\s+)?head|all\s+the\s+time|constant\w*)\b"),
    ],
    "pain": [
        _q("where", "Where", "Where exactly is the pain?", [],
           r"\b(?:knee|back|neck|shoulder|hip|ankle|wrist|elbow|foot|feet|hand|leg|arm|joint|muscle|jaw|tooth|teeth|ear|throat|eye)s?\b",
           kind="text"),
        _q("injury", "Injury", "Did it start after an injury or strain?",
           ["Yes, after an injury or strain", "No, it came on by itself"],
           r"\b(?:fell|fall(?:en)?|injur\w*|sprain\w*|twist\w*|strain\w*|lift\w*|hit|knock\w*)\b"),
    ],
    "general": [
        _q("pattern", "Pattern", "Has this happened before?",
           ["This is the first time", "On and off", "Getting worse over time"],
           r"\b(?:first\s+time|before|again|on\s+and\s+off|recurr\w*|getting\s+worse|keeps?\s+happening)\b"),
    ],
}

# Display order of every question kind.
_ORDER = ["onset", "severity", "location", "where", "character", "type", "feel", "what", "height",
          "when", "with", "injury", "pattern", "lungs", "warning", "background", "age"]

# ── Is this a personal symptom complaint? ───────────────────────────────
_SELF_CUE = re.compile(
    r"\b(?:I(?:'ve|'m|\s+have|\s+am)?\s+(?:have|had|got|keep\s+getting|having|"
    r"feel|feeling|been\s+having|been\s+feeling|suffering|woke\s+up\s+with|noticed|get)\b|"
    r"I(?:'m|\s+am)\s+(?:dizzy|nauseous|sick|tired|exhausted|coughing|vomiting|itchy|bloated|"
    r"constipated|wheezing|short\s+of\s+breath)|"
    r"my\s+\w+(?:\s+\w+)?\s+(?:hurts?|aches?|is\s+(?:sore|swollen|itchy|painful|red|burning)|"
    r"are\s+(?:sore|swollen|itchy|painful|red))|"
    r"there(?:'s|\s+is)\s+(?:a\s+)?(?:pain|lump|rash|swelling))",
    re.IGNORECASE,
)

# Symptom families: (name, trigger regex, warning signs to ask about).
_FAMILIES: list[tuple[str, re.Pattern, list[str]]] = [
    ("headache", re.compile(r"\b(?:headaches?|migraines?|head\s+(?:hurts|aches|pain))\b", re.I),
     ["sudden, very severe onset", "stiff neck or fever", "confusion, weakness or vision changes"]),
    ("chest", re.compile(r"\bchest\b", re.I),
     ["pain spreading to the arm, jaw or back", "shortness of breath", "sweating or feeling faint"]),
    ("breathing", re.compile(r"\b(?:short(?:ness)?\s+of\s+breath|breathless|wheez\w*|can'?t\s+breathe)\b", re.I),
     ["struggling to speak in full sentences", "blue or grey lips", "chest pain"]),
    ("cough", re.compile(r"\b(?:cough\w*|phlegm|sputum)\b", re.I),
     ["coughing up blood", "shortness of breath", "chest pain"]),
    ("fever", re.compile(r"\b(?:fever|feverish|temperature|chills)\b", re.I),
     ["a rash that doesn't fade when pressed", "stiff neck", "confusion or very drowsy"]),
    ("stomach", re.compile(r"\b(?:stomach|abdomen|abdominal|tummy|belly)\b|\b(?:vomit\w*|nause\w*|diarrh\w*|constipat\w*)\b", re.I),
     ["blood in vomit or black stools", "pain that keeps getting worse", "unable to keep fluids down"]),
    ("urinary", re.compile(r"\b(?:urin\w*|pee\w*|bladder|burning\s+when)\b", re.I),
     ["fever or back pain", "blood in the urine", "vomiting"]),
    ("skin", re.compile(r"\b(?:rash|hives|itch\w*|spots?|blisters?|lump)\b", re.I),
     ["swelling of the lips, face or tongue", "difficulty breathing", "rapidly spreading redness or fever"]),
    ("dizziness", re.compile(r"\b(?:dizz\w*|faint\w*|light-?headed|vertigo)\b", re.I),
     ["fainting or blacking out", "chest pain or palpitations", "slurred speech or weakness"]),
    ("pain", re.compile(r"\b(?:pain\w*|aches?|aching|hurts?|sore(?:ness)?|cramps?|swollen|swelling|stiff)\b", re.I),
     ["numbness or weakness", "fever", "unable to move or bear weight"]),
    ("general", re.compile(r"\b(?:tired|fatigue\w*|exhausted|weak(?:ness)?|insomnia|can'?t\s+sleep|"
                           r"anxious|anxiety|low\s+mood|palpitations?|bleeding|numb(?:ness|ed)?)\b", re.I),
     ["chest pain or fainting", "unexplained weight loss", "thoughts of harming yourself"]),
]

# ── Reasons not to ask ─────────────────────────────────────────────────
_DIRECT_QUESTION = re.compile(
    r"\b(?:can|could|should|may)\s+I\s+(?:take|use|have|drink|eat|mix|combine|give)\b|"
    r"\bis\s+it\s+(?:safe|ok|okay|alright|fine)\b|"
    r"\b(?:dose|dosage|how\s+much|how\s+many|interact\w*|side[- ]effects?|contraindicat\w*)\b|"
    r"\b(?:what\s+is|what\s+are|what\s+does|define|explain)\b(?!.*\b(?:caus\w*|wrong|happening)\b)",
    re.IGNORECASE,
)
_WANTS_ANSWER = re.compile(
    r"\b(?:just\s+(?:tell|answer|give)|no\s+questions|don'?t\s+ask|skip\s+the\s+questions|quick\s+answer)\b",
    re.IGNORECASE,
)

# ── Is a detail already given? ─────────────────────────────────────────
_SEVERITY = re.compile(
    r"\b(?:mild|slight|moderate|severe|terrible|unbearable|excruciating|worst|bad|awful|"
    r"intense|really\s+(?:bad|painful)|\d{1,2}\s*(?:/|out\s+of)\s*10)\b",
    re.IGNORECASE,
)
_ONSET = re.compile(
    r"\b(?:since|started|began|for\s+(?:a|an|the\s+past|\d+|a\s+few|several|two|three|four|five|six|seven)|"
    r"(?:yesterday|today|tonight|this\s+(?:morning|afternoon|evening|week))|"
    r"\d+\s*(?:hours?|days?|weeks?|months?|years?)|(?:hours?|days?|weeks?|months?)\s+ago|"
    r"on\s+and\s+off|comes\s+and\s+goes)\b",
    re.IGNORECASE,
)
_NO_BACKGROUND = re.compile(
    r"\b(?:on\s+no|not\s+on\s+any|no\s+regular|don'?t\s+take\s+any|no)\s+"
    r"(?:regular\s+)?(?:medicines?|medications?|meds|tablets|pills|conditions?|health\s+problems)\b",
    re.IGNORECASE,
)
_NO_WARNING = re.compile(r"\bno\s+(?:other\s+symptoms|fever|warning\s+signs|red\s+flags)\b", re.I)


def _known(profile: Any, key: str) -> bool:
    if not profile:
        return False
    value = profile.get(key) if isinstance(profile, dict) else getattr(profile, key, None)
    return bool(str(value or "").strip())


def _family(text: str) -> Optional[tuple[str, list[str]]]:
    for name, rx, signs in _FAMILIES:
        if rx.search(text):
            return name, signs
    return None


# A short message that only names a symptom ("cough for a week", "bad headache
# since morning", "'ve had a fever"): on the patient chat path it is the
# patient's own symptom, though it has no "I" or "my". Not a question.
_QUESTION_START = re.compile(r"^\W*(?:what|how|why|when|where|which|who|is|are|can|could|does|do|should|"
                             r"would|will|tell\s+me|explain|define)\b", re.IGNORECASE)
# A request for a task ("Write a Python script to sort a list of numbers") is not
# a symptom, whatever words it contains: "numbers" matched numbness and the
# patient was asked when it started and how bad it was.
_TASK_REQUEST = re.compile(r"^\W*(?:please\s+)?(?:write|create|make|generate|build|code|draft|compose|list|"
                           r"translate|summari[sz]e|convert|calculate|solve|design|plan|give\s+me|show\s+me|"
                           r"help\s+me\s+(?:write|with|make|create|code))\b", re.IGNORECASE)


def _terse_complaint(text: str) -> bool:
    return (len(text) <= 80 and "?" not in text and not _QUESTION_START.search(text)
            and _family(text) is not None)


def _speaks_of_own_symptom(text: str) -> bool:
    return bool(_SELF_CUE.search(text)) or _terse_complaint(text)


def is_symptom_complaint(message: str) -> bool:
    """True when the speaker describes their own symptom and is not asking a
    direct factual or medication question: such messages get a consultation-
    style answer (what it could be, what to do, when to get help)."""
    text = (message or "").replace("’", "'").strip()
    if not text or about_someone_else(text) or _DIRECT_QUESTION.search(text) or _TASK_REQUEST.search(text):
        return False
    return bool(_speaks_of_own_symptom(text) and _family(text))


def plan_clarification(message: str, profile: Any = None) -> Optional[dict]:
    """Questions to ask before answering ``message``, or None to answer now.

    ``profile`` is what is already known about the patient (their saved
    record and this consultation's details), as a dict or an object with the
    same attributes. Returns ``{"family", "questions", "text"}`` where each
    question is ``{"id", "text", "options", "kind"}``: ``kind`` "choice" offers
    the options as quick replies, "text" asks for a short typed answer.
    """
    text = (message or "").replace("’", "'").strip()
    if not text or len(text) > 600:
        return None
    if _WANTS_ANSWER.search(text) or about_someone_else(text):
        return None
    if _DIRECT_QUESTION.search(text) or _TASK_REQUEST.search(text):
        return None
    if not _speaks_of_own_symptom(text):
        return None
    family = _family(text)
    if family is None:
        return None
    name, signs = family

    facts = extract_health_facts(text)
    onset = severity = warning = background = age = None
    if not (facts.get("duration") or _ONSET.search(text)):
        onset = {
            "id": "onset", "label": "Started", "kind": "choice", "text": "When did it start?",
            "options": ["Today", "1–3 days ago", "4–7 days ago", "Over a week ago"],
        }
    if not _SEVERITY.search(text):
        severity = {
            "id": "severity", "label": "Severity", "kind": "choice", "text": "How bad is it?",
            "options": ["Mild", "Moderate", "Severe"],
        }
    if not _NO_WARNING.search(text):
        warning = {
            "id": "warning", "label": "Warning signs", "kind": "choice",
            "text": "Do you have any of these: " + ", ".join(signs) + "?",
            "options": ["None of these", "Yes, at least one"],
        }
    has_meds = facts.get("medications") or _known(profile, "medications")
    has_conditions = facts.get("conditions") or _known(profile, "conditions")
    if not (has_meds or has_conditions or _NO_BACKGROUND.search(text)):
        background = {
            "id": "background", "label": "Conditions or medicines", "kind": "text",
            "text": "Do you have any long-term conditions or take any regular medicines?",
            "options": [],
        }
    if not (facts.get("age") or _known(profile, "age")):
        age = {"id": "age", "label": "Age", "kind": "text", "text": "How old are you?", "options": []}

    specific = [
        {k: v for k, v in q.items() if k != "known"}
        for q in _SPECIFIC.get(name, []) if not q["known"].search(text)
    ]
    first, second = (specific + [None, None])[:2]

    # Pick by usefulness, then show in a natural consultation order. The
    # warning-signs question is always kept while it is unanswered.
    by_priority = [q for q in (onset, first, severity, second, background, age) if q]
    chosen = by_priority[: MAX_QUESTIONS - (1 if warning else 0)]
    if warning:
        chosen.append(warning)
    if len(chosen) < 2:
        return None  # enough to go on: answer straight away
    rank = {qid: i for i, qid in enumerate(_ORDER)}
    questions = sorted(chosen, key=lambda q: rank.get(q["id"], len(rank)))
    return {"family": name, "questions": questions, "text": clarification_text(questions)}


def clarification_text(questions: list[dict]) -> str:
    """The plain-text message shown (and stored) for a clarification turn."""
    lines = ["To give you advice that fits your situation, a few quick questions first:", ""]
    lines += [f"{i}. {q['text']}" for i, q in enumerate(questions, 1)]
    lines += [
        "",
        "You can tap an answer, type your own, or skip and I'll answer straight away. "
        "If you feel very unwell or it's getting worse quickly, call your local emergency number now.",
    ]
    return "\n".join(lines)


def combine_with_answers(original: str, answers: str) -> str:
    """The message the pipeline answers after a clarification turn."""
    answers = (answers or "").strip()
    if not answers or re.fullmatch(r"(?:please\s+)?(?:just\s+answer|skip)\.?", answers, re.IGNORECASE):
        return original
    return f"{original.strip()}\n\nMore details: {answers}"


# A patient who rates their symptom "Severe" is told to be seen today, by rule:
# the model was left to act on the rating and did not always (severe upper
# abdominal pain was told to wait "a few days").
SEVERE_NOTE = ("**Because you said it is severe:** please see a doctor today, even if none of the "
               "warning signs listed apply. If it gets worse quickly, call your local emergency number.")
_SEVERE_ANSWER = re.compile(r"\bseverity\s*:\s*severe\b", re.IGNORECASE)


def rated_severe(message: str) -> bool:
    """True when the patient's answers to the follow-up questions rate the symptom Severe."""
    details = (message or "").split("More details:", 1)
    return len(details) == 2 and bool(_SEVERE_ANSWER.search(details[1]))


# The model's own "See a doctor if" paragraph usually says to wait a few days,
# which contradicts the note for a Severe rating, so the note takes its place.
_SEE_DOCTOR_PARA = re.compile(
    r"^[ \t]*(?:\*\*)?See a doctor if:?(?:\*\*)?:?.*?(?=^[ \t]*(?:\*\*)?[A-Z][^\n:]{2,40}:|\Z)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL)


def apply_severe_note(answer: str) -> str:
    """Put SEVERE_NOTE where the answer's "See a doctor if" advice was, or at the end."""
    if _SEE_DOCTOR_PARA.search(answer or ""):
        return _SEE_DOCTOR_PARA.sub(lambda m: SEVERE_NOTE + "\n", answer, count=1).rstrip()
    return f"{(answer or '').rstrip()}\n\n{SEVERE_NOTE}"


# The warning signs the clarifying questions ask about are always shown, even
# when the patient skipped the questions and the model listed others (a rash
# answer listed signs of infection but not lip swelling or trouble breathing).
_STOP = {"or", "and", "the", "a", "an", "of", "to", "in", "that", "your", "you", "when", "very", "keeps"}


def _sign_mentioned(sign: str, answer: str) -> bool:
    words = [w for w in re.findall(r"[a-z]+", sign.lower()) if w not in _STOP and len(w) > 3]
    low = answer.lower()
    hits = sum(w[:6] in low for w in words)
    return bool(words) and hits * 2 >= len(words)


def add_missing_warning_signs(message: str, answer: str) -> str:
    """Add the symptom family's warning signs that the answer does not mention."""
    fam = _family(message.split("More details:", 1)[0])
    if not fam or fam[0] in ("pain", "general"):
        return answer
    missing = [s for s in fam[1] if not _sign_mentioned(s, answer)]
    if not missing:
        return answer
    listed = missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + " or " + missing[-1]
    line = f"**Also get urgent help if you have:** {listed}."
    body, sep, note = answer.rstrip().rpartition("\n\n_Some general advice was left out")
    if sep:
        return f"{body}\n{line}{sep}{note}"
    return f"{answer.rstrip()}\n{line}"
